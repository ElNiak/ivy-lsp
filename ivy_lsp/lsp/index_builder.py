"""Offline index builder for ``.ivy-index/`` directories.

Builds a pre-computed index for each protocol directory so that the LSP
server and MCP tools can start with a warm cache instead of re-parsing
every file on startup.

The build pipeline:

1. Discover ``.ivy`` files via :class:`IncludeResolver`.
2. Parse each file with :class:`TieredExtractor` (Tier 1 -> 2 -> 3).
3. Collect symbols, includes, exports, and requirements per file.
4. Build an :class:`IncludeGraph`, resolving each include as the server
   does, into other protocols' files and the standard library.
5. Compute test scopes for files with exports.
6. Optionally build a :class:`SemanticModel` and
   :class:`ScopedRequirementModel`.
7. Write all artifacts to ``protocol_dir/.ivy-index/``.

CLI entry point: :func:`cli_index` (for ``ivy-lsp index``).
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import logging
import multiprocessing
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple, TypeVar

import ivy_lsp
from ivy_lsp.core.environment import canonical_root_for_workers
from ivy_lsp.core.workspace.context import (
    empty_manifest_status,
    has_ivy_sources,
    protocol_directories,
    vouched_files,
)
from ivy_lsp.core.workspace.detection import detect_ivy_workspace
from ivy_lsp.infra.utils.hashing import content_unchanged, file_sha256
from ivy_lsp.lsp.library_index import LibraryRows

logger = logging.getLogger(__name__)

_T = TypeVar("_T")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_BUILDER_VERSION = ivy_lsp.__version__

# Tier labels — used in manifest entries and CLI reporting.
TIER_AST = "ast"
TIER_LEXER = "lexer"

#: How the per-file extraction actually ran. ``sequential`` is a deliberate
#: choice (one worker, or too few cache misses to be worth a pool);
#: ``sequential_fallback`` is a refused pool, which the Bash sandbox produces
#: on every call. Conflating the two is how a run whose parallel path never
#: executed still reported green.
EXEC_PARALLEL = "parallel"
EXEC_SEQUENTIAL = "sequential"
EXEC_SEQUENTIAL_FALLBACK = "sequential_fallback"
TIER_REGEX = "regex"
TIER_UNKNOWN = "unknown"

# Bumped whenever the on-disk requirements.json / manifest.json shape
# changes incompatibly. classify_files() in index_cache.py rejects a
# cached manifest stamped with a different version instead of silently
# reusing it -- a stale manifest predates RequirementNode.extraction_tier
# and its dicts would raise KeyError in RequirementNode.from_dict().
# The Language Server's start-up load refuses any other version too, and
# check_status() reads it stale_major so that a build of all protocols
# rebuilds it.
#
# 3: every exports.json row holds only its own file's declarations (no
# included file's exports or line numbers), and every stored test scope
# carries its kind (entry point or harness).
# 4: the stored include graph and test scopes are resolved as the server
# resolves an include, so they can name another protocol's file or a
# standard-library file, by a path relative to the protocol directory; the
# manifest vouches for those files under ``foreign_files``.
# 5: a stored line is its declaration's own line. A row built at 4 by the
# regex extractors could name the blank line before its declaration, or the
# line of a block's ``{`` for the block's first statement.
# 6: a stored test scope's role is the tester's own part, and a BGP speaker
# test's is peer; a scope stored at 5 holds the implementation's part
# (client and server swapped) and reads a BGP test as unknown.
# 7: a stored tag is an RFC tag; a local requirement label (``[8]``, ``[1c]``)
# is kept by neither store.
# 8: an action's stored line is its own declaration line, whatever its body or
# scope; a row stored at 7 could name its body's first statement, its ``{``
# line, or another object's same-named declaration.
# 9: a file stored below Tier 1 gives an ``export action`` or ``import action``
# its declaring row and its export's or import's row, each named by the action,
# and a dotted export or import its whole or nested name; a row stored at 8
# could name the keyword ``action`` or a dotted name's first part.
# 10: a monitor's requirement names the action it constrains by that action's
# declared, fully qualified name; a requirement stored at 9 by the parser could
# name a dotted target with its dots turned to underscores, or a monitor
# written inside an object by the monitor's own path (``x.spec.next`` for
# ``x.next``).
# 11: a file on an include cycle through itself is parsed once, as itself, and
# stores each of its own rows once; a file stored at 10 could hold each of its
# own symbols and requirements twice, the second copy read back through a file
# it includes, and could hold the rows of a library module's expansion
# (``vector[X]``) that the second copy placed in the file, which Ivy, reading the
# file once, places in the standard library instead.
# 12: a file stored below Tier 1 gives a local variable (a ``var`` in an action's,
# a monitor's or an ``implement``'s body) no row, names an ``invariant`` or a
# ``theorem`` by its ``[label]``, and gives an unlabelled ``property``, ``axiom``,
# ``conjecture`` or ``invariant`` no row; a row stored at 11 could name a local
# variable, or name an unlabelled statement by its formula's first name.
# 13: a protocol's stored index keeps the declarations Ivy places in the
# standard-library files of its include closure, a library module's expansion
# (``vector[X]``) included, apart from its own rows, by library file, with the
# build's record of the rows each of its files placed; the manifest vouches for
# every library file of that closure. An index stored at 12 holds no library
# declaration and vouches only for the library files its own files include.
# 14: every stored row records the keyword its declaration is written with
# (``decl_keyword``: ``relation``, ``var``, ``parameter``, ``instance``, ...), a
# generated name keeps ``synthetic`` when its row is nested, an action Ivy's
# parser generates for a monitor's body is ``synthetic``, and a ``parameter``
# with a default holds an individual's detail (``: bool``); a row stored at 13
# has no keyword, which every loader refuses.
# 15: the stored semantic model's nodes take their kind from each row's
# declaration keyword, a monitor's or an ``implement``'s own row makes no node,
# and a function records its return sort; a model stored at 14 could hold a
# second node, made from a monitor's or an ``implement``'s own row, beside its
# target's, read a kind from a row's detail, and hold a function with no return
# sort.
# 16: the stored semantic model's nodes are each a row's own, under an id of the
# row's file, line, qualified name and class (``symbol`` or ``type``), and a
# replaced node leaves no by-type entry; a model stored at 15 could hold one
# node for two rows of one name on one line, and a by-type entry for a node it
# no longer holds.
# 17: a row is ``synthetic`` exactly when Ivy's parser invented its name: an
# unlabelled formula's counter name (``prop27``) is, a monitor's or an
# ``implement``'s own row is only when its target's name is, and an unlabelled
# formula placed at an ``instance`` line stores the keyword its counter names; a
# row stored at 16 could mark a monitor of a library module's expansion
# (``vector[t].get``), leave an unlabelled formula unmarked and store
# ``conjecture`` for an expanded ``invariant``.
# 18: every stored requirement record keeps its manifest entry's ``note`` and
# ``witness`` as written (``""`` when the entry has none); a record stored at 17
# has neither.
INDEX_FORMAT_VERSION = 18

# Cap on the per-file parse_error stored in the manifest. A formatted Ivy
# error list can run to thousands of characters; the leading portion names
# the error and its location, which is what a reader needs.
_PARSE_ERROR_MAX_CHARS = 500

# Completeness labels — used in manifest entries.
COMPLETENESS_COMPLETE = "complete"
COMPLETENESS_PARTIAL = "partial"
COMPLETENESS_MISSING = "missing"


def default_workers() -> int:
    """Worker processes to use when a caller expresses no preference.

    Indexing is a batch parse of every file in a protocol, so the useful
    default is parallel. It was 1, which made apt's 330-file full parse exceed
    every timeout it runs under and read as an unfixable hang rather than as a
    missing flag -- the same build finishes in ~5 min at 8 workers.

    Two cores are left free so an interactive machine stays usable, and the
    result is capped because the win flattens well before core count. A process
    pool that cannot start (the sandbox refuses one) falls back to sequential
    in ``_extract_parallel``, so this default is safe where it cannot be
    honoured.

    Returns:
        A worker count of at least 1.
    """
    return max(1, min(8, (os.cpu_count() or 2) - 2))


def _sha256_from_bytes(data: bytes) -> str:
    """Compute SHA-256 hex digest from in-memory bytes."""
    return hashlib.sha256(data).hexdigest()


def _error_manifest_entry(
    mtime: float = 0.0,
    size: int = 0,
    sha256: str = "",
    completeness: str = COMPLETENESS_MISSING,
) -> dict:
    """Build a manifest entry for a file that failed reading or parsing."""
    return {
        "mtime": mtime,
        "size": size,
        "sha256": sha256,
        "completeness": completeness,
        "parse_tier": TIER_UNKNOWN,
    }


def _foreign_manifest_entry(path: str) -> dict:
    """Build the manifest entry that vouches for a file outside the protocol.

    It carries what an own file's entry carries for staleness, and nothing
    about parsing: the builder never parses such a file. A file that cannot be
    read gets no mtime, so both staleness checks count it as changed.

    Args:
        path: The file's absolute path.

    Returns:
        ``{"mtime", "size", "sha256"}``.
    """
    try:
        stat = os.stat(path)
        return {
            "mtime": stat.st_mtime,
            "size": stat.st_size,
            "sha256": file_sha256(path),
        }
    except OSError as exc:
        logger.warning("Cannot read %s for the manifest: %s", path, exc)
        return {"mtime": None, "size": 0, "sha256": ""}


def _tier_label(tier: int) -> str:
    """Map tier number to a human-readable label."""
    return {1: TIER_AST, 2: TIER_LEXER, 3: TIER_REGEX}.get(tier, TIER_UNKNOWN)


# ---------------------------------------------------------------------------
# Worker process helpers (top-level for ProcessPoolExecutor picklability)
# ---------------------------------------------------------------------------


from ivy_lsp.infra.utils.process import worker_init as _worker_init


@dataclass
class FileExtractionResult:
    """Result of extracting a single .ivy file.

    All fields are plain Python objects so instances are picklable and can be
    transferred across process boundaries via :mod:`multiprocessing`.
    """

    rel_path: str
    symbols: list = field(default_factory=list)
    includes: list = field(default_factory=list)
    exports: dict = field(default_factory=dict)
    requirements: list = field(default_factory=list)
    library: dict = field(default_factory=dict)
    manifest_entry: dict = field(default_factory=dict)
    tier_label: str = TIER_UNKNOWN
    tier1_errors: list = field(default_factory=list)
    sha256: str = ""
    error: Optional[str] = None


def _extract_one_file(
    filepath: str,
    protocol_dir: str,
    resolver_config: dict,
    fast: bool,
    parser_timeout: Optional[float],
    precomputed_sha: str = "",
    holder: str = "index",
    library_dir: Optional[str] = None,
) -> FileExtractionResult:
    """Extract symbols, includes, exports, requirements, and manifest data for one file.

    This function is intentionally defined at module level (not as a method) so
    that it can be pickled and dispatched to worker processes via
    :class:`concurrent.futures.ProcessPoolExecutor`.

    Args:
        filepath: Absolute path to the ``.ivy`` file to process.
        protocol_dir: Absolute path to the protocol directory (used to compute
            relative paths for the output maps).
        resolver_config: Serialised :class:`IncludeResolver` config dict produced
            by :meth:`IncludeResolver.to_config_dict`.  The resolver is
            reconstructed inside this function so no non-picklable objects are
            passed across the process boundary.
        fast: If ``True``, skip Tier 1 (AST parser) and use Tier 2/3 only.
        parser_timeout: Seconds to allow the parser lock to be acquired (Tier 1).
            ``None`` waits the configured ``lock_timeout``.
        precomputed_sha: If non-empty, reuse this SHA-256 instead of recomputing.
        holder: Label the parser lock carries during this file's Tier 1 parse.
            A plain string, so it pickles to pool workers.
        library_dir: The standard library's real directory. When set and Tier 1
            parsed the file, the library declarations its parse placed are
            returned too, keyed by library path relative to the protocol
            directory (:func:`ast_to_symbols.library_declarations`).

    Returns:
        :class:`FileExtractionResult` populated with all extracted data.
        If the file cannot be read, ``result.error`` is set and all other
        collection fields are empty.
    """
    from ivy_lsp.core.analysis.light_mode_extractor import extract_exports_imports_light
    from ivy_lsp.core.analysis.requirement_extractor import (
        extract_exports_imports_full,
        extract_requirements,
    )
    from ivy_lsp.core.indexer.include_resolver import IncludeResolver
    from ivy_lsp.core.parsing.ast_to_symbols import library_declarations
    from ivy_lsp.core.parsing.tiered_extractor import TieredExtractor
    from ivy_lsp.infra.utils.path_normalize import remap_node_id

    rel_path = os.path.relpath(filepath, protocol_dir)

    # Reconstruct the resolver from its serialised config
    resolver = IncludeResolver.from_config(resolver_config)

    # -- Read source ----------------------------------------------------------
    # Read raw bytes once: compute SHA from the binary representation (matching
    # _file_sha256 semantics), then decode for the parser.
    try:
        with open(filepath, "rb") as fh:
            raw = fh.read()
    except OSError as exc:
        return FileExtractionResult(
            rel_path=rel_path,
            manifest_entry=_error_manifest_entry(),
            error=f"read error: {rel_path}: {exc}",
        )

    sha = precomputed_sha or _sha256_from_bytes(raw)
    source = raw.decode("utf-8", errors="replace")

    # -- Parse with TieredExtractor ------------------------------------------
    extractor = TieredExtractor(
        resolve_callback=resolver.resolve,
        parser_timeout=0.0 if fast else parser_timeout,
        skip_tier1=fast,
        stdlib_resolve_callback=resolver.resolve_stdlib,
        holder=holder,
    )

    try:
        result = extractor.extract(source, filepath)
    except Exception as exc:
        logger.warning("Extraction failed for %s: %s", rel_path, exc)
        try:
            stat = os.stat(filepath)
        except OSError:
            stat = None
        return FileExtractionResult(
            rel_path=rel_path,
            manifest_entry=_error_manifest_entry(
                mtime=stat.st_mtime if stat else 0.0,
                size=stat.st_size if stat else 0,
                sha256=sha,
                completeness=COMPLETENESS_PARTIAL,
            ),
            error=f"parse error: {rel_path}: {exc}",
        )

    # -- Symbols and includes ------------------------------------------------
    symbols = [s.to_dict() for s in result.symbols]
    includes = list(result.includes)

    # -- Library declarations --------------------------------------------------
    library: Dict[str, list] = {}
    if result.ast is not None and library_dir:
        protocol_real = os.path.realpath(protocol_dir)
        try:
            placed = library_declarations(
                result.ast, filepath, library_dir, _library_source
            )
            library = {
                os.path.relpath(path, protocol_real): [s.to_dict() for s in rows]
                for path, rows in placed.items()
            }
        except Exception as exc:
            logger.warning(
                "Library declaration extraction failed for %s: %s", rel_path, exc
            )

    # -- Exports / imports ---------------------------------------------------
    try:
        # AST-grade when Tier 1 produced one, mirroring the deep-indexer
        # worker (parallel_indexer.py) -- otherwise one artifact would
        # carry AST-grade requirements (below) alongside lexer-grade
        # exports, e.g. misreading "export action name(...) = {...}" as
        # exporting the literal word "action".
        if result.ast is not None:
            export_info = extract_exports_imports_full(result.ast, filepath, source)
        else:
            export_info = extract_exports_imports_light(source, filepath)
        exports = export_info.to_dict()
        export_error: Optional[str] = None
    except Exception as exc:
        logger.warning("Export/import extraction failed for %s: %s", rel_path, exc)
        from ivy_lsp.core.analysis.test_scope import ExportImportInfo

        export_info = ExportImportInfo(file=filepath)
        exports = export_info.to_dict()
        export_error = f"export error: {rel_path}: {exc}"

    # -- Requirements --------------------------------------------------------
    requirements: list = []
    req_error: Optional[str] = None
    try:
        reqs, _writes = extract_requirements(source, filepath, ast=result.ast)
        for r in reqs:
            r.file = rel_path
            r.id = remap_node_id(r.id, lambda _p: rel_path)
        requirements = [r.to_dict() for r in reqs]
    except Exception as exc:
        logger.warning("Requirement extraction failed for %s: %s", rel_path, exc)
        req_error = f"requirement error: {rel_path}: {exc}"

    # -- Tier-1 error details ------------------------------------------------
    tier1_errors = [
        {
            "file": rel_path,
            "error_type": e.error_type,
            "message": e.message,
        }
        for e in result.errors
        if e.tier == 1
    ]

    # -- Manifest entry ------------------------------------------------------
    completeness = COMPLETENESS_COMPLETE if not result.errors else COMPLETENESS_PARTIAL
    try:
        stat = os.stat(filepath)
    except OSError:
        stat = None
    tier = _tier_label(result.tier_used)
    manifest_entry = {
        "mtime": stat.st_mtime if stat else 0.0,
        "size": stat.st_size if stat else 0,
        "sha256": sha,
        "completeness": completeness,
        "parse_tier": tier,
    }

    # Persist why Tier 1 was abandoned. classify_files() replays a cached
    # entry verbatim, so without this the reason is gone after one rebuild
    # and a "lexer" tier becomes unexplainable -- which is the state the
    # QUIC index was found in.
    if tier1_errors:
        first = tier1_errors[0]
        manifest_entry["parse_error"] = f"{first['error_type']}: {first['message']}"[
            :_PARSE_ERROR_MAX_CHARS
        ]

    # Aggregate any soft errors into a single string
    soft_errors = [e for e in [export_error, req_error] if e is not None]
    combined_error: Optional[str] = "; ".join(soft_errors) if soft_errors else None

    return FileExtractionResult(
        rel_path=rel_path,
        symbols=symbols,
        includes=includes,
        exports=exports,
        requirements=requirements,
        library=library,
        manifest_entry=manifest_entry,
        tier_label=tier,
        tier1_errors=tier1_errors,
        sha256=sha,
        error=combined_error,
    )


_LIBRARY_SOURCES: Dict[Tuple[str, int, int], str] = {}


def _library_source(path: str) -> Optional[str]:
    """Return a library file's text, read once per process while it is unchanged.

    Args:
        path: The library file's real path.

    Returns:
        Its text, or None when it cannot be read.
    """
    try:
        stat = os.stat(path)
        key = (path, stat.st_mtime_ns, stat.st_size)
        text = _LIBRARY_SOURCES.get(key)
        if text is None:
            with open(path, encoding="utf-8", errors="replace") as fh:
                text = fh.read()
            _LIBRARY_SOURCES[key] = text
        return text
    except OSError as exc:
        logger.warning("Cannot read the library file %s: %s", path, exc)
        return None


# ---------------------------------------------------------------------------
# IndexBuilder
# ---------------------------------------------------------------------------


class IndexBuilder:
    """Offline index builder for ``.ivy-index/`` directories.

    Builds a complete pre-computed index for one or more protocol
    directories under a workspace root.  Each build holds the process-wide
    build lock from its outermost entry to its end, so it never runs beside a
    semantic-model or requirement-graph build (see :meth:`_under_build_lock`).
    """

    def __init__(
        self,
        workspace_root: str,
        workspace_config: Any,
        fast: bool = False,
        force: bool = False,
        workers: int = 1,
        allow_tier_downgrade: bool = False,
    ) -> None:
        """Initialize the builder.

        Args:
            workspace_root: Absolute path to workspace root
                (contains ``protocol-testing/``).
            workspace_config: :class:`WorkspaceConfig` from workspace
                detection.
            fast: If ``True``, use Tier 2 (lexer) only.  Default
                ``False`` (Tier 1 full parse).
            force: If ``True``, rebuild even if index appears fresh.
            workers: Number of parallel worker processes for file
                extraction.  Values < 1 are clamped to 1 (sequential).
            allow_tier_downgrade: Permit a ``fast`` build to replace an
                existing ``ast`` index.  Default ``False``, which refuses
                the write instead -- see :meth:`build_protocol`.
        """
        self.workspace_root = os.path.abspath(workspace_root)
        self.workspace_config = workspace_config
        self.fast = fast
        self.force = force
        self.workers = max(1, workers)
        self.allow_tier_downgrade = allow_tier_downgrade
        # Reset per protocol in build_protocol, so build_all cannot report one
        # protocol's fallback against the next protocol's summary.
        self._execution_mode = EXEC_SEQUENTIAL
        self._fallback_reason: Optional[str] = None

    # -- Private helpers for build_protocol phases --------------------------

    @staticmethod
    def _existing_default_tier(index_dir: str) -> Optional[str]:
        """Return the ``default_parse_tier`` already recorded in *index_dir*.

        Args:
            index_dir: The protocol's ``.ivy-index`` directory.

        Returns:
            The recorded tier, or ``None`` when no readable manifest exists.
            An unreadable manifest reads as absent so a damaged index can
            always be rebuilt.
        """
        manifest_path = os.path.join(index_dir, "manifest.json")
        try:
            with open(manifest_path, "r", encoding="utf-8") as fh:
                return json.load(fh).get("default_parse_tier")
        except (OSError, ValueError):
            return None

    def _create_protocol_resolver(self, protocol_dir: str) -> Optional[tuple]:
        """Create an IncludeResolver with staging for *protocol_dir*.

        Returns ``(resolver, ivy_files, layers)`` on success, or ``None``
        when no ``.ivy`` files are found after staging.
        """
        from ivy_lsp.core.indexer.include_resolver import IncludeResolver
        from ivy_lsp.core.workspace.detection import _apply_marker, _read_marker

        protocol_rel = os.path.relpath(protocol_dir, self.workspace_root)

        marker_path = os.path.join(protocol_dir, ".ivyworkspace")
        marker_data = _read_marker(marker_path)
        proto_config = None
        if marker_data is not None:
            proto_config = _apply_marker(marker_path, marker_data)

        if proto_config is not None:
            layers = proto_config.workspace_layers
            exclude = proto_config.exclude_paths
        else:
            layers = self.workspace_config.workspace_layers
            exclude = self.workspace_config.exclude_paths

        resolver = IncludeResolver(
            workspace_root=self.workspace_root,
            exclude_paths=exclude,
            include_paths=[protocol_rel],
            workspace_layers=layers,
        )
        try:
            resolver.create_staging_directory()
            if layers:
                resolver.build_layered_staging()
        except Exception:
            logger.warning(
                "Staging creation failed for %s; Tier 1 may not resolve all includes",
                os.path.basename(protocol_dir),
            )
        ivy_files = resolver.find_all_ivy_files(root=protocol_dir)
        if not ivy_files:
            return None
        return resolver, ivy_files, layers

    def _resolve_include_graph(
        self,
        protocol_dir: str,
        resolver,
        ivy_files: List[str],
    ) -> tuple:
        """Resolve every file's includes as the server does, across protocols.

        A file's includes are the ``include`` lines of its own text, read as a
        server's scan reads them; a full parse's include names list every
        module the parser pulled in, which is not what the file includes. Each
        resolves through *resolver*: the including file's own folder first,
        then the workspace's layers, then Ivy's standard library. The walk
        starts from the protocol's own files. A file it reaches under another
        protocol directory is read in turn, until nothing new is reached, as a
        scan reads the workspace files a test includes, and it gets an
        export/import row from that scan's extractor. A standard-library file
        is a leaf, as a scan never reads one. A file outside the workspace root
        has no protocol-relative path that a copy of the workspace keeps, so it
        is left out, and one WARNING per build names what was left out.

        Paths are relative to the protocol directory, so another protocol's
        file reads ``../quic/...`` and a standard-library file
        ``../../ivy/include/1.7/...``. The resolver answers with real paths, so
        they are taken against the directory's real path.

        Args:
            protocol_dir: The protocol directory being built.
            resolver: The protocol's :class:`IncludeResolver`.
            ivy_files: The protocol's own ``.ivy`` files, as absolute paths.

        Returns:
            ``(include_graph, foreign_rows, foreign_files)``: the graph; the
            rows of the other protocols' files it reaches, which decide a
            scope's kind and actions and are never stored; and every file
            outside the protocol the graph names, by protocol-relative path,
            with its absolute path.
        """
        from ivy_lsp.core.analysis.light_mode_extractor import (
            extract_exports_imports_light,
        )
        from ivy_lsp.core.indexer.workspace_indexer import _try_tokenize
        from ivy_lsp.core.parsing.symbols import IncludeGraph
        from ivy_lsp.core.patterns import INCLUDE_RE

        protocol_real = os.path.realpath(protocol_dir)
        root_real = os.path.realpath(self.workspace_root)
        other_protocols = [
            real
            for real in map(os.path.realpath, protocol_directories(self.workspace_root))
            if real != protocol_real
        ]

        def _inside(path: str, directory: str) -> bool:
            return path.startswith(directory + os.sep)

        include_graph = IncludeGraph()
        foreign_rows: Dict[str, Any] = {}
        foreign_files: Dict[str, str] = {}
        left_out: Dict[str, str] = {}
        walk = [(path, os.path.relpath(path, protocol_dir)) for path in ivy_files]
        while walk:
            from_path, from_rel = walk.pop()
            try:
                # Include lines are ASCII; a file in another encoding keeps them.
                with open(from_path, encoding="utf-8", errors="replace") as fh:
                    source = fh.read()
            except OSError as exc:
                logger.warning("Cannot read %s for its includes: %s", from_rel, exc)
                continue
            if from_rel in foreign_files:
                # The scan's own reading: one token stream, and the regex
                # extractor when the lexer reports errors.
                try:
                    foreign_rows[from_rel] = extract_exports_imports_light(
                        source,
                        from_path,
                        token_stream=_try_tokenize(source, from_path),
                    )
                except Exception as exc:
                    logger.warning(
                        "Cannot read the export lines of %s: %s", from_rel, exc
                    )
            for name in INCLUDE_RE.findall(source):
                target = resolver.resolve(name, from_path)
                if target is None:
                    continue
                target = os.path.realpath(target)
                own = _inside(target, protocol_real)
                if not own and not _inside(target, root_real):
                    left_out.setdefault(target, from_rel)
                    continue
                target_rel = os.path.relpath(target, protocol_real)
                include_graph.add_edge(from_rel, target_rel)
                if own or target_rel in foreign_files:
                    continue
                foreign_files[target_rel] = target
                if any(_inside(target, other) for other in other_protocols):
                    walk.append((target, target_rel))

        if left_out:
            logger.warning(
                "[%s] %d included file(s) outside the workspace root %s are left "
                "out of the stored include graph, which names files by a path "
                "relative to the protocol directory: %s",
                os.path.basename(protocol_dir),
                len(left_out),
                root_real,
                "; ".join(
                    f"{target} (included by {from_rel})"
                    for target, from_rel in sorted(left_out.items())[:3]
                ),
            )
        return include_graph, foreign_rows, foreign_files

    def _library_dir(self, resolver) -> Optional[str]:
        """Return the standard library's real directory, if inside the root.

        A library file outside the workspace root has no protocol-relative
        path that a copy of the workspace keeps, so, as the include graph
        leaves such a file out, no library declaration is stored from it.

        Args:
            resolver: The protocol's :class:`IncludeResolver`.

        Returns:
            The real directory, or None.
        """
        library = resolver.std_include_dir()
        if not library:
            return None
        real = os.path.realpath(library)
        root_real = os.path.realpath(self.workspace_root)
        return real if real.startswith(root_real + os.sep) else None

    def _library_closure(
        self,
        protocol_dir: str,
        resolver,
        foreign_files: Dict[str, str],
        library_dir: Optional[str],
        library_rows: LibraryRows,
    ) -> Dict[str, str]:
        """Return every standard-library file of the protocol's include closure.

        The include graph stops at a library file, as a scan does. This walk
        goes on through each library file's own ``include`` lines, so the
        manifest vouches for every library file the stored library
        declarations can come from; a library file a stored row names is added
        too. Nothing it reaches enters the include graph or a test scope.

        Args:
            protocol_dir: The protocol directory being built.
            resolver: The protocol's :class:`IncludeResolver`.
            foreign_files: The files outside the protocol the graph names.
            library_dir: The standard library's real directory, or None.
            library_rows: The library declarations this build stores.

        Returns:
            Protocol-relative path -> real path, for each library file.
        """
        from ivy_lsp.core.patterns import INCLUDE_RE

        if not library_dir:
            return {}
        protocol_real = os.path.realpath(protocol_dir)

        def _in_library(path: str) -> bool:
            return path.startswith(library_dir + os.sep)

        walk = [p for p in foreign_files.values() if _in_library(os.path.realpath(p))]
        walk.extend(
            os.path.join(protocol_real, rel) for rel in library_rows.library_paths()
        )
        found: Dict[str, str] = {}
        while walk:
            path = os.path.realpath(walk.pop())
            rel = os.path.relpath(path, protocol_real)
            if rel in found:
                continue
            found[rel] = path
            source = _library_source(path)
            if source is None:
                continue
            for name in INCLUDE_RE.findall(source):
                target = resolver.resolve(name, path)
                if target is not None and _in_library(os.path.realpath(target)):
                    walk.append(target)
        return found

    def _build_models(
        self,
        protocol_dir: str,
        protocol: str,
        resolver,
        ivy_files: List[str],
        requirements_map: Dict[str, list],
        scopes: Dict,
        symbols_map: Dict[str, list],
        includes_raw: Dict[str, List[str]],
        manifest_files: Dict[str, dict],
    ) -> tuple:
        """Build the optional SemanticModel and ScopedRequirementModel.

        Returns ``(semantic_model, requirement_graph)``; either may be ``None``.
        """
        semantic_model = None
        try:
            from ivy_lsp.core.semantic.model_builder import (
                PrecomputedFileData,
                build_semantic_model,
            )

            def _find_files(root: str) -> List[str]:
                return [os.path.relpath(f, root) for f in ivy_files]

            # Build precomputed dict from Phase B extraction results
            tier_label_to_num = {"ast": 1, "lexer": 2, "regex": 3}
            precomputed: Dict[str, PrecomputedFileData] = {}
            for rel_path, syms in symbols_map.items():
                abs_path = os.path.join(protocol_dir, rel_path)
                tier_label = manifest_files.get(rel_path, {}).get(
                    "parse_tier", "unknown"
                )
                tier_num = tier_label_to_num.get(tier_label, 3)
                precomputed[abs_path] = PrecomputedFileData(
                    symbols=syms,
                    includes=includes_raw.get(rel_path, []),
                    tier_used=tier_num,
                )

            semantic_model = build_semantic_model(
                root=protocol_dir,
                find_files_fn=_find_files,
                include_resolver=resolver.resolve,
                precomputed_extractions=precomputed,
                holder="index",
            )
        except Exception as exc:
            logger.warning("Semantic model build failed for %s: %s", protocol, exc)

        requirement_graph = None
        try:
            from ivy_lsp.core.analysis.requirement_graph import RequirementNode
            from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel

            req_graph = ScopedRequirementModel()
            for rel_path, reqs_list in requirements_map.items():
                for req_dict in reqs_list:
                    try:
                        node = RequirementNode.from_dict(req_dict)
                        req_graph.add_requirement(node)
                    except Exception as exc:
                        logger.warning(
                            "Skipped a malformed requirement entry from %s in "
                            "protocol %s: %s",
                            rel_path,
                            protocol,
                            exc,
                        )
            for scope in scopes.values():
                req_graph.register_test_scope(scope)
            requirement_graph = req_graph
        except Exception as exc:
            logger.warning("Requirement graph build failed for %s: %s", protocol, exc)

        return semantic_model, requirement_graph

    # -- The build lock -----------------------------------------------------

    @staticmethod
    def _under_build_lock(
        build: Callable[[], _T],
        on_complete: Optional[Callable[[], None]],
        what: str,
    ) -> _T:
        """Run *build*, then *on_complete*, holding the process-wide build lock.

        Taken once per build, at its outermost entry, with holder ``index``
        (68 Q11).  The lock is not re-entrant: *build* must never reach
        :meth:`build_protocol` or :meth:`build_all`.  Released on every path.

        Args:
            build: The unlocked build body.
            on_complete: Called after *build* returns and before the lock is
                released, so a build queued behind this one sees what it did
                (``ivy_index`` reloads its workspace context and invalidates
                the model caches here).  Not called when *build* raises.  It
                runs holding the build lock, so it must never wait on a gated
                builder (``get``, ``get_or_wait``, ``wait_for_active``): that
                builder is queued behind this build.  A raise from it is logged
                at WARNING and the build's result is still returned.
            what: Names the build in that WARNING.

        Returns:
            What *build* returned.
        """
        from ivy_lsp.core.parsing.parser_session import (
            acquire_build_lock,
            release_build_lock,
        )

        acquire_build_lock("index")
        try:
            result = build()
            if on_complete is not None:
                try:
                    on_complete()
                except Exception:
                    logger.warning(
                        "Index build of %s: its on_complete callback raised; "
                        "the build's result stands and the build lock is released",
                        what,
                        exc_info=True,
                    )
            return result
        finally:
            release_build_lock()

    # -- Public API ---------------------------------------------------------

    def build_protocol(
        self,
        protocol_dir: str,
        *,
        on_complete: Optional[Callable[[], None]] = None,
    ) -> dict:
        """Build ``.ivy-index/`` for a single protocol directory.

        Holds the build lock for the whole build (:meth:`_under_build_lock`).

        Args:
            protocol_dir: The protocol directory to index.
            on_complete: Called inside the build lock after the build returns.

        Returns:
            Summary dict with protocol name, file count, test count,
            timing, and any errors encountered.
        """
        return self._under_build_lock(
            lambda: self._build_protocol_unlocked(protocol_dir),
            on_complete,
            os.path.basename(os.path.abspath(protocol_dir)),
        )

    def _build_protocol_unlocked(self, protocol_dir: str) -> dict:
        """Build one protocol's ``.ivy-index/``; the caller holds the build lock.

        Returns:
            The summary dict :meth:`build_protocol` returns.
        """
        protocol_dir = os.path.abspath(protocol_dir)
        protocol = os.path.basename(protocol_dir)
        t0 = time.monotonic()
        errors: List[str] = []

        logger.info("Building index for protocol %s at %s", protocol, protocol_dir)

        self._execution_mode = EXEC_SEQUENTIAL
        self._fallback_reason = None

        # Counted, not merely tested for emptiness: "indexed 0 files" is a
        # defect only when sources existed to index, and the two cases are
        # indistinguishable without this number.
        available = glob.glob(os.path.join(protocol_dir, "**", "*.ivy"), recursive=True)

        # Skip protocols with no .ivy files before investing in staging
        if not available:
            logger.info("No .ivy files in %s, skipping", protocol_dir)
            return {
                "protocol": protocol,
                "files": 0,
                "files_available": 0,
                "tests": 0,
                "elapsed_ms": round((time.monotonic() - t0) * 1000, 1),
                "status": "empty",
            }

        # -- 1. Discover .ivy files ----------------------------------------
        result = self._create_protocol_resolver(protocol_dir)
        if result is None:
            logger.warning("No .ivy files found in %s", protocol_dir)
            return {
                "protocol": protocol,
                "files": 0,
                "files_available": len(available),
                "tests": 0,
                "elapsed_ms": 0.0,
                "status": "empty",
            }
        resolver, ivy_files, _layers = result

        logger.info("Found %d .ivy files for protocol %s", len(ivy_files), protocol)

        # -- 2-4. Parse files, collect artifacts ---------------------------
        manifest_files: Dict[str, dict] = {}
        symbols_map: Dict[str, list] = {}
        includes_raw: Dict[str, List[str]] = {}
        exports_map: Dict[str, dict] = {}
        requirements_map: Dict[str, list] = {}
        tier_counts: Dict[str, int] = {
            TIER_AST: 0,
            TIER_LEXER: 0,
            TIER_REGEX: 0,
            TIER_UNKNOWN: 0,
        }

        # Serialise the resolver once so _extract_one_file() can reconstruct it.
        # The staging_dir is included in the config dict so the worker process
        # can resolve cross-directory includes.
        resolver_config = resolver.to_config_dict()

        # -- Load existing index cache from .ivy-index/ --------------------
        from ivy_lsp.lsp.index_cache import (
            CachedIndex,
            classify_files,
            load_cached_index,
        )

        index_dir_existing = os.path.join(protocol_dir, ".ivy-index")
        cached = (
            load_cached_index(index_dir_existing) if not self.force else CachedIndex()
        )
        # Only re-attempt degraded entries when this build could do better
        # than the one that produced them.
        from ivy_lsp.core.parsing.tiered_extractor import (
            tier1_available as _tier1_available,
        )

        cr = classify_files(
            ivy_files=ivy_files,
            protocol_dir=protocol_dir,
            cached=cached,
            force=self.force,
            tier_labels={
                TIER_AST: TIER_AST,
                TIER_LEXER: TIER_LEXER,
                TIER_REGEX: TIER_REGEX,
                TIER_UNKNOWN: TIER_UNKNOWN,
            },
            retry_degraded=(not self.fast and _tier1_available()),
        )
        symbols_map = dict(cr.symbols_map)
        includes_raw = dict(cr.includes_raw)
        exports_map = dict(cr.exports_map)
        requirements_map = dict(cr.requirements_map)
        manifest_files = dict(cr.manifest_files)
        tier_counts = dict(cr.tier_counts)
        files_to_extract = cr.files_to_extract
        sha_for_file = cr.sha_for_file
        cache_hits = cr.cache_hits
        cache_misses = cr.cache_misses
        library_dir = self._library_dir(resolver)
        library_rows = LibraryRows()
        for rel_path, rows in cr.library_rows.items():
            library_rows.add(rel_path, rows)

        # -- Phase B: extract cache misses (parallel or sequential) --------
        if self.workers > 1 and len(files_to_extract) > 3:
            # Claimed before the attempt; _extract_parallel downgrades it again
            # if the pool is refused.
            self._execution_mode = EXEC_PARALLEL
            extraction_results = self._extract_parallel(
                files_to_extract=files_to_extract,
                protocol_dir=protocol_dir,
                resolver_config=resolver_config,
                fast=self.fast,
                parser_timeout=None,
                sha_for_file=sha_for_file,
                library_dir=library_dir,
            )
        else:
            extraction_results = [
                _extract_one_file(
                    filepath=filepath,
                    protocol_dir=protocol_dir,
                    resolver_config=resolver_config,
                    fast=self.fast,
                    parser_timeout=None,
                    precomputed_sha=sha_for_file.get(filepath, ""),
                    library_dir=library_dir,
                )
                for filepath in files_to_extract
            ]

        # -- Phase C: integrate extraction results into maps ---------------
        for file_result in extraction_results:
            rel_path = file_result.rel_path

            if file_result.error and file_result.manifest_entry.get("completeness") in (
                COMPLETENESS_MISSING,
                None,
            ):
                # Unreadable file — only a manifest entry was produced
                logger.warning("Cannot read %s: %s", rel_path, file_result.error)
                manifest_files[rel_path] = file_result.manifest_entry
                errors.append(file_result.error)
                continue

            if file_result.error and not file_result.symbols:
                # Parse failure — manifest entry with parse-error metadata
                logger.warning(
                    "Extraction failed for %s: %s", rel_path, file_result.error
                )
                manifest_files[rel_path] = file_result.manifest_entry
                errors.append(file_result.error)
                continue

            # Happy path: populate all maps
            symbols_map[rel_path] = file_result.symbols
            includes_raw[rel_path] = file_result.includes
            exports_map[rel_path] = file_result.exports
            requirements_map[rel_path] = file_result.requirements
            library_rows.add(rel_path, file_result.library)
            manifest_files[rel_path] = file_result.manifest_entry
            tier_label = file_result.tier_label
            tier_counts[tier_label] = tier_counts.get(tier_label, 0) + 1

            # Propagate soft errors (export / requirement extraction failures)
            if file_result.error:
                errors.append(file_result.error)

        # -- Log cache hit rate -------------------------------------------
        total_processed = cache_hits + cache_misses
        if total_processed > 0:
            hit_pct = 100.0 * cache_hits / total_processed
            logger.info(
                "Cache hit rate for %s: %d/%d files (%.1f%%) — %d parsed, %d from cache",
                protocol,
                cache_hits,
                total_processed,
                hit_pct,
                cache_misses,
                cache_hits,
            )

        # -- 5. Build the include graph as the server resolves it ----------
        include_graph, foreign_rows, foreign_files = self._resolve_include_graph(
            protocol_dir, resolver, ivy_files
        )
        library_files = self._library_closure(
            protocol_dir, resolver, foreign_files, library_dir, library_rows
        )

        # -- 6-7. Compute test scopes -------------------------------------
        from ivy_lsp.core.analysis.test_scope import (
            ExportImportInfo,
            TestScope,
            detect_test_role,
            is_placed_as_test,
            scope_kind,
        )

        # Build export info map keyed by relative path
        file_exports: Dict[str, ExportImportInfo] = {}
        for rel_path, exp_dict in exports_map.items():
            try:
                file_exports[rel_path] = ExportImportInfo.from_dict(exp_dict)
            except Exception as exc:
                logger.warning(
                    "Skipped a malformed export entry for %s during scope "
                    "computation: %s",
                    rel_path,
                    exc,
                )

        # Paths here are relative to the protocol directory, which is where
        # test placement is read. Only the protocol's own files are judged; the
        # other protocols' rows count towards a closure, as a scan's do.
        closure_row_of: Dict[str, ExportImportInfo] = {**foreign_rows, **file_exports}
        scopes: Dict[str, TestScope] = {}
        for rel_path, info in file_exports.items():
            closure = {rel_path}
            closure |= include_graph.get_transitive_includes(rel_path)
            closure_rows = [closure_row_of[f] for f in closure if f in closure_row_of]
            kind = scope_kind(is_placed_as_test(rel_path), info, closure_rows)
            if kind is None:
                continue

            all_exports: List[str] = []
            all_imports: List[str] = []
            for f_info in closure_rows:
                all_exports.extend(f_info.exports)
                all_imports.extend(f_info.imports)

            frozen_closure = frozenset(closure)
            scope = TestScope(
                test_file=rel_path,
                include_closure=frozen_closure,
                exported_actions=frozenset(all_exports),
                imported_actions=frozenset(all_imports),
                tester_role=detect_test_role(frozen_closure),
                kind=kind,
            )
            test_name = os.path.basename(rel_path).replace(".ivy", "")
            scopes[test_name] = scope

        # -- 8-9. Build optional SemanticModel and ScopedRequirementModel ---
        semantic_model, requirement_graph = self._build_models(
            protocol_dir,
            protocol,
            resolver,
            ivy_files,
            requirements_map,
            scopes,
            symbols_map,
            includes_raw,
            manifest_files,
        )

        # -- 10. Write output to .ivy-index/ --------------------------------
        from ivy_lsp.core.parsing.tiered_extractor import tier1_available
        from ivy_lsp.lsp.index_writer import write_index_artifacts

        index_dir = os.path.join(protocol_dir, ".ivy-index")

        # Build manifest. default_parse_tier is policy (fast or not); it is
        # deliberately kept separate from tier1_available, which is capability
        # (whether the ivy parser is importable in this builder process) --
        # a fast build's policy choice must not be conflated with what the
        # process could actually do.
        default_tier = TIER_LEXER if self.fast else TIER_AST
        manifest = {
            "version": INDEX_FORMAT_VERSION,
            "protocol": protocol,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "builder_version": _BUILDER_VERSION,
            "default_parse_tier": default_tier,
            "tier1_available": tier1_available(),
            "files": manifest_files,
            # Beside "files", never in it: "files" is the protocol's own, the
            # extraction candidates and the stored rows' keys.
            "foreign_files": {
                rel_path: _foreign_manifest_entry(path)
                for rel_path, path in sorted({**foreign_files, **library_files}.items())
            },
        }

        # A fast build writes `lexer` as policy, not because parsing failed, and
        # write_index_artifacts replaces manifest.json unconditionally -- so a
        # fast rebuild silently downgrades a healthy `ast` index and, because
        # build_mcp_model requires `ast` for the cached graph, sends the whole
        # workspace back to the full rebuild that the 600s timeout kills.
        # Measured on apt 2026-09-08: the merged model lost 27% of its nodes
        # (23,304 -> 16,937) with no error raised anywhere.
        #
        # The write is refused rather than warned about, because the operator
        # who reaches for `fast` is usually the one whose full build just timed
        # out -- exactly when a warning is least likely to be read and the
        # damage is worst.
        existing_tier = self._existing_default_tier(index_dir)
        if (
            default_tier == TIER_LEXER
            and existing_tier == TIER_AST
            and not self.allow_tier_downgrade
        ):
            # Neither text names the override: the MCP tool takes none, and the
            # CLI's flag stays a deliberate look-up in its --help.
            logger.error(
                "[%s] refusing fast rebuild: would downgrade an existing "
                "'%s' index to '%s'. Re-run without fast.",
                protocol,
                TIER_AST,
                TIER_LEXER,
            )
            return {
                "protocol": protocol,
                "files": len(ivy_files),
                "tests": len(scopes),
                "elapsed_ms": round((time.monotonic() - t0) * 1000, 1),
                "status": "refused_tier_downgrade",
                "errors": [
                    f"A fast build would replace this protocol's existing "
                    f"'{TIER_AST}' index with '{TIER_LEXER}'. Nothing was "
                    f"written. Re-run without fast to keep full-parse "
                    f"fidelity."
                ],
                "parse_tiers": None,
                "tier1_failures": None,
            }

        write_index_artifacts(
            index_dir=index_dir,
            manifest=manifest,
            symbols_map=symbols_map,
            includes_map=include_graph.to_edges(),
            includes_raw=includes_raw,
            exports_map=exports_map,
            requirements_map=requirements_map,
            semantic_model=semantic_model,
            requirement_graph=requirement_graph,
            library_declarations=library_rows.stored(),
            library_contributions=library_rows.record(library_files),
        )

        elapsed = (time.monotonic() - t0) * 1000
        logger.info(
            "Index built for %s: %d files, %d tests, %.1fms",
            protocol,
            len(ivy_files),
            len(scopes),
            elapsed,
        )

        # Summarize tier-1 failures by category for actionable output.
        # Sourced from the manifest rather than from this run's extractions,
        # so a file that degraded on an earlier build and came back as a
        # cache hit is still reported instead of silently disappearing.
        failure_summary: List[Dict[str, Any]] = []
        degraded = [
            (rel_path, entry["parse_error"])
            for rel_path, entry in manifest_files.items()
            if entry.get("parse_error")
        ]
        if degraded:
            # Group by error message to deduplicate
            from collections import Counter

            msg_counts: Counter = Counter()
            msg_files: Dict[str, List[str]] = {}
            for rel_path, msg in degraded:
                msg_counts[msg] += 1
                msg_files.setdefault(msg, []).append(rel_path)
            for msg, count in msg_counts.most_common():
                files_sample = msg_files[msg][:3]
                failure_summary.append(
                    {
                        "reason": msg,
                        "count": count,
                        "files_sample": files_sample,
                    }
                )

        # Remove zero-count tiers for cleaner output
        tier_counts_clean = {k: v for k, v in tier_counts.items() if v > 0}

        # A staging directory that vanished mid-build is why 39 of QUIC's 199
        # files fell to the lexer tier while every source was fine. None means
        # no staging path was ever created, which is not the same as one that
        # was created and is now gone.
        staging_dir = resolver_config.get("staging_dir")
        staging_dir_present = os.path.isdir(staging_dir) if staging_dir else None

        return {
            "protocol": protocol,
            "files": len(ivy_files),
            "files_available": len(available),
            "tests": len(scopes),
            "elapsed_ms": round(elapsed, 1),
            "status": "ok",
            "errors": errors if errors else None,
            "parse_tiers": tier_counts_clean,
            "tier1_failures": failure_summary if failure_summary else None,
            # Policy, capability and outcome, kept apart. `lexer` files under an
            # `ast` policy, or alongside parse errors, mean degradation; `lexer`
            # under a `lexer` policy with no parse errors is just a fast build.
            "default_parse_tier": default_tier,
            "tier1_available": manifest["tier1_available"],
            "parse_errors": len(degraded),
            "staging_dir_present": staging_dir_present,
            "execution_mode": self._execution_mode,
            "fallback_reason": self._fallback_reason,
        }

    def _extract_parallel(
        self,
        files_to_extract: List[str],
        protocol_dir: str,
        resolver_config: dict,
        fast: bool,
        parser_timeout: Optional[float],
        sha_for_file: Optional[Dict[str, str]] = None,
        library_dir: Optional[str] = None,
    ) -> List[FileExtractionResult]:
        """Extract multiple files in parallel using a process pool.

        Args:
            files_to_extract: Absolute paths to ``.ivy`` files.
            protocol_dir: Protocol directory for relative path computation.
            resolver_config: Serialised resolver config (picklable).
            fast: If ``True``, skip Tier 1 (AST parser) and use Tier 2/3 only.
            parser_timeout: Timeout for the Tier 1 parser lock; ``None`` waits
                the configured ``lock_timeout``.
            sha_for_file: Pre-computed SHA-256 per filepath (avoids double hash).
            library_dir: Passed to each :func:`_extract_one_file`.

        Returns:
            List of :class:`FileExtractionResult`, one per input file.
            Failed workers produce results with ``error`` set.
        """
        import concurrent.futures

        sha_map = sha_for_file or {}
        results: List[FileExtractionResult] = []

        parent_path = list(sys.path)
        # Each worker records its Ivy install against this process's
        # canonical root, so a child importing another copy is reported.
        canonical_root = canonical_root_for_workers(self.workspace_root)

        try:
            # Spawn, never fork: a worker forked from the threaded language
            # server can inherit a held lock and hang, and the server then
            # never exits.
            executor = concurrent.futures.ProcessPoolExecutor(
                max_workers=self.workers,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_worker_init,
                initargs=(parent_path, canonical_root),
            )
        except (PermissionError, OSError) as exc:
            # Recorded, not merely logged. The Bash sandbox denies
            # ProcessPoolExecutor unconditionally, and parallel is now the
            # default, so this is the common path rather than the rare one --
            # a log line nobody reads is how a degraded run looks green.
            self._execution_mode = EXEC_SEQUENTIAL_FALLBACK
            self._fallback_reason = type(exc).__name__
            logger.warning(
                "ProcessPoolExecutor unavailable (%s), falling back to sequential",
                exc,
            )
            return [
                _extract_one_file(
                    fp,
                    protocol_dir,
                    resolver_config,
                    fast,
                    parser_timeout,
                    precomputed_sha=sha_map.get(fp, ""),
                    library_dir=library_dir,
                )
                for fp in files_to_extract
            ]

        with executor:
            future_to_path = {}
            for filepath in files_to_extract:
                future = executor.submit(
                    _extract_one_file,
                    filepath=filepath,
                    protocol_dir=protocol_dir,
                    resolver_config=resolver_config,
                    fast=fast,
                    parser_timeout=parser_timeout,
                    precomputed_sha=sha_map.get(filepath, ""),
                    library_dir=library_dir,
                )
                future_to_path[future] = filepath

            for future in concurrent.futures.as_completed(future_to_path):
                filepath = future_to_path[future]
                rel_path = os.path.relpath(filepath, protocol_dir)
                try:
                    result = future.result()
                    results.append(result)
                except Exception as exc:
                    logger.warning("Worker failed for %s: %s", rel_path, exc)
                    # Produce a minimal error result so the caller can
                    # record the failure in the manifest.
                    results.append(
                        FileExtractionResult(
                            rel_path=rel_path,
                            manifest_entry=_error_manifest_entry(),
                            error=f"worker error: {rel_path}: {exc}",
                        )
                    )

        return results

    def build_all(
        self, *, on_complete: Optional[Callable[[], None]] = None
    ) -> List[dict]:
        """Build every protocol directory that has ``.ivy`` sources.

        Holds the build lock once for every protocol (:meth:`_under_build_lock`);
        each protocol runs the unlocked body, never the locking
        :meth:`build_protocol`.

        Args:
            on_complete: Called inside the build lock after the last protocol.

        Returns:
            List of summary dicts (one per protocol).
        """
        return self._under_build_lock(
            self._build_all_unlocked, on_complete, "all protocols"
        )

    def _build_all_unlocked(self) -> List[dict]:
        """Build every protocol with sources; the caller holds the build lock.

        Returns:
            The summary dicts :meth:`build_all` returns.
        """
        summaries: List[dict] = []
        for candidate in protocol_directories(self.workspace_root):
            protocol = os.path.basename(candidate)
            # A source-less directory is neither built nor reported.
            if not has_ivy_sources(candidate):
                logger.info("Skipping %s: no .ivy sources (empty)", protocol)
                continue

            if not self.force:
                status = self.check_status(candidate)
                if status["status"] == "fresh":
                    logger.info(
                        "Skipping %s: index is fresh (%d files)",
                        protocol,
                        status["total_files"],
                    )
                    summaries.append(
                        {
                            "protocol": protocol,
                            "files": status["total_files"],
                            "tests": 0,
                            "elapsed_ms": 0.0,
                            "status": "skipped_fresh",
                        }
                    )
                    continue

            summary = self._build_protocol_unlocked(candidate)
            summaries.append(summary)

        return summaries

    def check_status(self, protocol_dir: str) -> dict:
        """Check staleness of existing index without rebuilding.

        An index whose manifest records a format other than
        ``INDEX_FORMAT_VERSION`` reads ``stale_major``, with every stored file
        counted as changed, so a build of all protocols rebuilds it.

        Args:
            protocol_dir: The protocol directory whose ``.ivy-index/`` to check.

        Returns:
            Dict with protocol, status, changed_files, total_files.
        """
        protocol_dir = os.path.abspath(protocol_dir)
        protocol = os.path.basename(protocol_dir)
        manifest_path = os.path.join(protocol_dir, ".ivy-index", "manifest.json")

        # Source-less comes first, before any manifest is read: a leftover
        # manifest that lists files still describes an empty directory.
        if not has_ivy_sources(protocol_dir):
            return {
                "protocol": protocol,
                "status": "empty",
                "changed_files": 0,
                "total_files": 0,
            }

        if not os.path.isfile(manifest_path):
            # No index at all. That is only stale if there is something to
            # index: http/ (a lone .gitkeep) and system/ (empty scaffold
            # subdirectories) ship no .ivy files, so a rebuild would write
            # nothing and they answered stale_major forever. Same rule as the
            # empty-manifest branch below.
            return {
                "protocol": protocol,
                "status": empty_manifest_status(protocol_dir),
                "changed_files": 0,
                "total_files": 0,
            }

        try:
            with open(manifest_path) as f:
                manifest = json.load(f)
        except (OSError, json.JSONDecodeError):
            return {
                "protocol": protocol,
                "status": "stale_major",
                "changed_files": 0,
                "total_files": 0,
            }

        files_meta = manifest.get("files", {})

        # An index stored in another format is never loaded and every one of
        # its entries is a cache miss, so it must be rebuilt however unchanged
        # its sources are. Reading it fresh made a build of all protocols
        # skip it, leaving the protocol with no loadable index.
        if manifest.get("version") != INDEX_FORMAT_VERSION:
            stored = len(vouched_files(manifest))
            return {
                "protocol": protocol,
                "status": "stale_major",
                "changed_files": stored,
                "total_files": stored,
            }

        if not files_meta:
            return {
                "protocol": protocol,
                "status": empty_manifest_status(protocol_dir),
                "changed_files": 0,
                "total_files": 0,
            }

        vouched = vouched_files(manifest)
        total = len(vouched)
        changed = 0

        for rel_path, meta in vouched.items():
            expected_mtime = meta.get("mtime") if isinstance(meta, dict) else None
            if expected_mtime is None:
                changed += 1
                continue

            abs_path = os.path.join(protocol_dir, rel_path)
            try:
                actual_mtime = os.path.getmtime(abs_path)
            except OSError:
                changed += 1
                continue

            # mtime is a cheap negative check, never the authority -- see the
            # matching comment in WorkspaceContext._check_staleness. A file
            # rewritten with identical content moves its mtime without changing
            # what the index describes, and counting that as changed made apt
            # permanently stale_major.
            if abs(actual_mtime - expected_mtime) > 1.0 and not content_unchanged(
                abs_path, meta.get("sha256")
            ):
                changed += 1

        if changed == 0:
            status = "fresh"
        elif total > 0 and (changed / total) < 0.10:
            status = "stale_minor"
        else:
            status = "stale_major"

        return {
            "protocol": protocol,
            "status": status,
            "changed_files": changed,
            "total_files": total,
        }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def cli_index(args: list) -> int:
    """CLI entry point for ``ivy-lsp index``.

    Parse args:
        - First positional arg: protocol dir (or ``--all`` for all)
        - ``--fast``: use Tier 2 only
        - ``--force``: rebuild even if fresh
        - ``--status``: check staleness without rebuilding

    Returns:
        0 on success, 1 on error.
    """
    parser = argparse.ArgumentParser(
        prog="ivy-lsp index",
        description="Build .ivy-index/ for protocol directories.",
    )
    parser.add_argument(
        "protocol_dir",
        nargs="?",
        default=None,
        help="Path to a protocol directory. Omit with --all to index all protocols.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        dest="build_all",
        help="Build index for all protocols under protocol-testing/.",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Use Tier 2 (lexer) only, skip full parser.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild even if index appears fresh.",
    )
    parser.add_argument(
        "--allow-tier-downgrade",
        action="store_true",
        help=(
            "Permit --fast to replace an existing full-parse (ast) index. "
            "Refused by default, because the replacement is silent and costs "
            "model fidelity."
        ),
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Check staleness without rebuilding.",
    )
    parser.add_argument(
        "--workers",
        "-j",
        type=int,
        default=default_workers(),
        help=(
            "Number of parallel worker processes for file extraction "
            f"(default: {default_workers()} on this machine; 1 is sequential)."
        ),
    )

    parsed = parser.parse_args(args)

    if not parsed.protocol_dir and not parsed.build_all:
        parser.error("Provide a protocol directory or use --all.")
        return 1  # pragma: no cover

    # Detect workspace
    if parsed.protocol_dir:
        start_dir = os.path.abspath(parsed.protocol_dir)
    else:
        start_dir = os.getcwd()

    ws_config = detect_ivy_workspace(start_dir)

    builder = IndexBuilder(
        workspace_root=ws_config.workspace_root,
        workspace_config=ws_config,
        fast=parsed.fast,
        force=parsed.force,
        workers=parsed.workers,
        allow_tier_downgrade=parsed.allow_tier_downgrade,
    )

    try:
        if parsed.status:
            if parsed.build_all:
                for candidate in protocol_directories(ws_config.workspace_root):
                    result = builder.check_status(candidate)
                    print(json.dumps(result, indent=2))
            elif parsed.protocol_dir:
                result = builder.check_status(parsed.protocol_dir)
                print(json.dumps(result, indent=2))
            return 0

        if parsed.build_all:
            summaries = builder.build_all()
        else:
            summaries = [builder.build_protocol(parsed.protocol_dir)]

        for s in summaries:
            print(json.dumps(s, indent=2))

        # Return 1 if any protocol had a non-ok status (excluding skipped)
        if any(
            s.get("status") not in ("ok", "skipped_fresh", "empty") for s in summaries
        ):
            return 1
        return 0

    except Exception as exc:
        logger.error("Index build failed: %s", exc, exc_info=True)
        print(f"Error: {exc}", file=sys.stderr)
        return 1
