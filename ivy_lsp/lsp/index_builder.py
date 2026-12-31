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
import multiprocessing
import os
import sys
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import (
    Any,
    Callable,
    Dict,
    FrozenSet,
    Iterable,
    List,
    Optional,
    Tuple,
    TypeVar,
)

import ivy_lsp
from ivy_lsp.core.environment import canonical_root_for_workers
from ivy_lsp.core.workspace.context import (
    CORRUPT_MANIFEST,
    build_finds_sources,
    change_since_stored,
    closed_folders,
    excluded_folders_changed,
    has_ivy_sources,
    protocol_directories,
    read_manifest,
    scan_for_ivy_sources,
    second_name_refusal,
    stored_index_path,
    stored_index_refusal,
    vouched_files,
)
from ivy_lsp.core.workspace.detection import (
    FaultyMarker,
    detect_ivy_workspace,
    layers_of_a_protocol,
    workspace_exclude_paths,
)
from ivy_lsp.infra.config import get_config
from ivy_lsp.infra.observability import get_logger
from ivy_lsp.infra.progress import progress
from ivy_lsp.infra.utils.child_python import before_workers_start
from ivy_lsp.infra.utils.closed_path import cannot_be_read
from ivy_lsp.infra.utils.folder_exclusion import path_in_workspace, why_not_searched
from ivy_lsp.infra.utils.hashing import file_sha256
from ivy_lsp.infra.utils.linked_folders import linked_folder_of, linked_protocol_folders
from ivy_lsp.infra.utils.process import (
    POOL_REFUSALS,
    no_worker_left,
    submit_to_pool,
    wait_in_pool,
)
from ivy_lsp.infra.utils.process import worker_init as _worker_init
from ivy_lsp.infra.utils.protocol_names import identifier_problem
from ivy_lsp.infra.utils.protocol_store import way_out
from ivy_lsp.lsp.library_index import LibraryRows

logger = get_logger(__name__)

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
# reusing it -- the rows of a stale index lack what this engine reads in
# them (each note below says what) or say it otherwise.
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
# 19: the stored semantic model's only edges are ``CALLS``, each from the
# declaration whose body holds the call (a monitor's or an ``implement``'s call
# credited to the action it wraps) to every holder of the name Ivy resolves, in
# the caller's file and then its File scope; a model stored at 18 holds
# ``CONTAINS``, ``USES``, ``HAS_PARAM``, ``RETURNS_TYPE``, ``INCLUDES``,
# ``COVERS`` and ``MONITORS`` edges, types the engine no longer has, and
# ``CALLS`` resolved by leaf name.
# 20: the stored semantic model's ``CALLS`` include every inline call (an action
# named inside an expression in an action's, a monitor's or an ``implement``'s
# body) and reach only action holders; a model stored at 19 lacks every inline
# call and the bare ``f(y);``, ``(a,b) := f(x)`` and ``call x := f(y)``
# statements (Ivy's parser makes them calls; the old regex path read only
# ``call name``).
# 21: an action declared inside a ``...`` continuation object, its monitors'
# targets and its requirements keep every enclosing object's name
# (``frame.ack.handle``), and the lexer tier names a requirement's action by its
# objects; a row or requirement stored at 20 could read ``ack.handle``, and a
# lexer-tier one the bare ``handle``.
# 22: a model stored at 21 lacks every call made in a module's body: each
# instance's copy now calls what its module's body calls.
# 23: a model stored at 22 lacks every call made in a library module's body
# (``ivy/include/1.7``): a protocol file's copy of one now calls what its body
# calls, as a copy of a protocol module does.
# 24: a model stored at 23 lacks every call made through a value's sort: a
# method call ``v.m(…)`` on a formal, a ``var`` local, a state variable or a
# local typed one step from its right side now calls its sort's member action
# (``S.m``, else the ``m`` beside ``S``, and each variant's own ``m``).
# 25: a model stored at 24 places a protocol file's module-copy action rows, and
# the source line of the calls in their bodies, on the module's member lines or on
# an earlier declaration of the same name; each now sits on its copy's
# ``instance`` line, as Ivy places it.
# 26: a model stored at 25 lacks the row of each struct field Ivy's parser reads
# (keyword ``field``, its sort as detail), a destructor's sort, a variant's
# ``variant`` keyword and base (``of B``), and every call made through a struct
# field (``p.payload.append``; ``var f := p.payload.value(i)``, ``call f.handle``);
# it also lacks a module copy's variants and the calls dispatched to them, the row
# the lexer scan gives a variant (``variant this of B``), and the library store's
# struct field rows.
# 27: a model stored at 26 can hold, as a requirement's formula text, Ivy's
# object repr (``<ivy.ivy_ast.Exists object at 0x…>``) of a formula that is
# quantified (``exists I. …``, ``forall X. …``), binds a name (``$f X. …``) or
# tests a variant (``x isa t``), or holds one that does (``~exists I. …``): an
# address that changes on every build. Ivy's AST now prints these
# (``(exists I:t. …)``), so the text is the same on every build.
# 28: a model stored at 27 lacks every call made through a local initialised by a
# bare field read (``var w := p.f``, ``var w := S.f(p)``): such a local now takes
# the sort the field steps to, as Ivy types it, so a call through it reaches that
# sort's member.
# 29: a model stored at 28 lacks every call made through a local copied whole from a
# formal or a local (``var q := p``): such a local now takes its source's sort, as
# Ivy types it, so a call through it reaches that sort's member.
# 30: a model stored at 29 carries no format stamp of its own: the semantic model
# now stamps its pickle (``SEMANTIC_MODEL_FORMAT``), and a model pickle beside a
# current manifest with no stamp or another one is quarantined and named ``stale``.
# 31: the files, ids and edge ends of a model stored at 30, and the files its symbol,
# library and export rows name, are the absolute paths of the checkout that built it,
# so in a moved or copied checkout they name files of the old place; each is now
# relative to the protocol directory, and a reader places it where the protocol lies.
# The manifest of an index stored at 30 does not say which excluded folders its build
# was given.
# 32: a requirement is a statement as written: it has the id ``file:line:n``, ``n``
# its place among the requirement statements that start on the line, and a module's is
# stored once, in the module's file, with the target ``mm.go``. An index stored at 31
# names it ``file:line``, so of two on one line it keeps one, holds one row per
# ``instance`` of the module, on the ``instance`` line, and none for a module nothing
# instantiates, and counts a loop's invariant as an ``assert``. At 31 a file that Ivy's
# parser refuses has targets as they are written and an ``around`` unsplit; its texts
# run on past a statement with no ``;`` and keep the comments inside one. No row at 31
# says which tests enclose its statement or what it demands of ``_generating``.
# The row of a line's RFC tags has the id ``file:line:tags``; at 31 it ends in ``:0``,
# as the id of a requirement on that line now does.
# At 31 a file that Ivy's lexer refuses too has no row for its ``var`` and ``parameter``
# declarations.
# 33: a requirement's row says whether its statement asserts nothing (``trivial``) and
# has a place for the predicate's normal form (``assertion_expr``), and the row of a
# line's RFC tags says what its own verdict was read from (``verdict``) beside the same
# place; no row at 32 has these.
# 34: a requirement's row names its column ``start_col``; a row at 33 names it ``col``,
# and is refused where it is read.
# 35: ``requirements.json`` holds for each file its ``requirements`` and its ``writes``,
# the assignments it makes and the action each belongs to, and the stored requirement
# graph is whole: it has the actions, the state variables, and the edges between them
# and the requirements. An index stored at 34 has the requirements alone.
# 36: a row says whether an ``instance`` or ``instantiate`` statement copied its
# declaration from a module (``expansion``), and an action and a state variable of the
# stored requirement graph say it too; no row at 35 does.
# 37: a light tier names an assignment's target as Ivy's parser does where it finds the
# name declared in the same file (``loc:x`` for a local, ``fml:x`` for a parameter,
# ``o.x`` for the state of an enclosing object); another, such as a parameter that only
# an included file declares, stays as it is written, as every target does at 36. Every
# target of a call is an assignment, and each name of a declaration list has a row; an
# index stored at 36 can lack a call's targets and all names of a list but the first.
# A protocol whose folder is a link goes by the link's name, in the ids of the stored
# requirement graph's actions and state variables and where another protocol includes
# its files (``../quic/...``). At 36 both have the folder that the link leads to, and
# includes into one outside the workspace are missing.
INDEX_FORMAT_VERSION = 37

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
    pool that the system refuses (as the sandbox does) falls back to sequential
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


def _downgrade_refusal(
    fast: bool, forced_tier: Optional[int], new_tier: str
) -> Tuple[str, str]:
    """Word the refusal to replace a full-parse index with a weaker build.

    Neither text names the override: the MCP tool takes none, and the CLI's flag
    stays a deliberate look-up in its --help. Each names everything a full parse
    needs changed: ``fast``, the ``force_tier`` setting, or both.

    Args:
        fast: Whether the refused build is a fast one.
        forced_tier: The ``force_tier`` setting when it starts below the parser,
            else ``None``.
        new_tier: The label the refused build would have recorded.

    Returns:
        The log line's text and the summary's error text.
    """
    if fast:
        rebuild, build = "fast rebuild", "A fast build"
    else:
        rebuild = f"rebuild under force_tier {forced_tier}"
        build = f"The force_tier setting is {forced_tier}, so this build"
    if forced_tier is None:
        remedy, how = "Re-run without fast", ""
    else:
        remedy = "Re-run without fast and set" if fast else "Set"
        remedy += " force_tier to 0"
        how = " (IVY_LSP_FORCE_TIER, or .ivy-lsp.yaml)"
    restart = "; a running server reads it only at its start" if how else ""
    return (
        f"refusing {rebuild}: would downgrade an existing '{TIER_AST}' index to "
        f"'{new_tier}'. {remedy}.",
        f"{build} would replace this protocol's existing '{TIER_AST}' index with "
        f"'{new_tier}'. Nothing was written. {remedy}{how} to keep full-parse "
        f"fidelity{restart}.",
    )


def file_scope_of(
    scopes: Iterable[Any], include_graph: Any, protocol_dir: str
) -> Callable[[str], FrozenSet[str]]:
    """Return each file's File scope, as ``get_scope_files_for_file`` defines it.

    A file that a test scope's include closure holds sees the union of the
    closures of every scope holding it; a file none holds sees itself and the
    files it transitively includes. The scopes' and the graph's paths are
    relative to *protocol_dir* (another protocol's file reads ``../quic/...``);
    each is joined to it and normalized, once, as is the file asked about. The
    scopes are read once, here; an unheld file's scope is computed when first
    asked.

    Args:
        scopes: Objects with an ``include_closure`` of relative paths
            (``TestScope``), read in one pass.
        include_graph: An object with ``get_transitive_includes(rel_path)``
            (``IncludeGraph``), over relative paths.
        protocol_dir: The directory the paths are relative to.

    Returns:
        A file's File scope from its absolute path, as normalized absolute paths.
    """
    base = os.path.normpath(protocol_dir)

    def absolute(rel_path: str) -> str:
        return os.path.normpath(os.path.join(base, rel_path))

    abs_of: Dict[str, str] = {}
    abs_closures: List[FrozenSet[str]] = []
    holding: Dict[str, List[int]] = defaultdict(list)
    for index, scope in enumerate(scopes):
        for rel_path in scope.include_closure:
            holding[rel_path].append(index)
            if rel_path not in abs_of:
                abs_of[rel_path] = absolute(rel_path)
        abs_closures.append(frozenset(abs_of[f] for f in scope.include_closure))
    # Files held by the same scopes share one union.
    unions: Dict[Tuple[int, ...], FrozenSet[str]] = {}
    known: Dict[str, FrozenSet[str]] = {}
    for rel_path, indices in holding.items():
        key = tuple(indices)
        union = unions.get(key)
        if union is None:
            union = frozenset().union(*(abs_closures[i] for i in key))
            unions[key] = union
        known[abs_of[rel_path]] = union

    def scope_of(path: str) -> FrozenSet[str]:
        path = os.path.normpath(path)
        scope = known.get(path)
        if scope is None:
            reached = include_graph.get_transitive_includes(os.path.relpath(path, base))
            scope = frozenset([path, *(absolute(f) for f in reached)])
            known[path] = scope
        return scope

    return scope_of


# ---------------------------------------------------------------------------
# Worker process helpers (top-level for ProcessPoolExecutor picklability)
# ---------------------------------------------------------------------------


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
    writes: list = field(default_factory=list)
    library: dict = field(default_factory=dict)
    manifest_entry: dict = field(default_factory=dict)
    tier_label: str = TIER_UNKNOWN
    tier1_errors: list = field(default_factory=list)
    sha256: str = ""
    error: Optional[str] = None


def _stored_rows(symbols: List[Any], rel_path: str) -> List[dict]:
    # A file's rows as the index stores them, each naming the file by *rel_path*.
    for symbol in symbols:
        symbol.set_file(rel_path)
    return [symbol.to_dict() for symbol in symbols]


def _extract_one_file(
    filepath: str,
    protocol_dir: str,
    resolver_config: dict,
    fast: bool,
    parser_timeout: Optional[float],
    precomputed_sha: str = "",
    holder: str = "index",
    library_dir: Optional[str] = None,
    force_tier: Optional[int] = None,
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
        force_tier: The tier to start at, as :meth:`TieredExtractor.extract`
            takes it. A build always gives it: with ``None`` a worker reads the
            setting itself, which may no longer be the one the index is
            labelled with.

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
        result = extractor.extract(source, filepath, force_tier=force_tier)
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
    symbols = _stored_rows(result.symbols, rel_path)
    includes = list(result.includes)

    # -- Library declarations --------------------------------------------------
    library: Dict[str, list] = {}
    if result.ast is not None and library_dir:
        protocol_real = os.path.realpath(protocol_dir)
        try:
            placed = library_declarations(
                result.ast, filepath, library_dir, _library_source
            )
            for path, rows in placed.items():
                library_rel = os.path.relpath(path, protocol_real)
                library[library_rel] = _stored_rows(rows, library_rel)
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
        export_info.file = rel_path
        exports = export_info.to_dict()
        export_error: Optional[str] = None
    except Exception as exc:
        logger.warning("Export/import extraction failed for %s: %s", rel_path, exc)
        from ivy_lsp.core.analysis.test_scope import ExportImportInfo

        export_info = ExportImportInfo(file=rel_path)
        exports = export_info.to_dict()
        export_error = f"export error: {rel_path}: {exc}"

    # -- Requirements --------------------------------------------------------
    requirements: list = []
    writes: list = []
    req_error: Optional[str] = None
    try:
        reqs, file_writes = extract_requirements(source, filepath, ast=result.ast)
        for r in reqs:
            r.id = remap_node_id(r.id, r.file, rel_path)
            r.file = rel_path
        requirements = [r.to_dict() for r in reqs]
        writes = [w.to_dict() for w in file_writes]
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
        writes=writes,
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


def listed_protocol_dir(protocol_dir: str) -> str:
    """Name a protocol directory as the listing of its parent folder spells it.

    On a disk that ignores letter case, ``protocol-testing/BGP`` opens the
    folder ``bgp``. The protocol is ``bgp`` all the same: the load reads the
    name from the listing, and refuses an index that was built for another one.

    Args:
        protocol_dir: The protocol directory's path, as a caller wrote it.

    Returns:
        The absolute path, its last part as listed. A folder that is a link
        keeps the link's own name, and a path that names nothing listed is
        returned as it is.
    """
    protocol_dir = os.path.abspath(protocol_dir)
    parent, name = os.path.split(protocol_dir)
    try:
        listed = os.listdir(parent)
        # lstat, not os.path.samefile: a link beside the folder that it leads
        # to is another name, not another spelling.
        asked = os.lstat(protocol_dir)
    except OSError as exc:
        logger.debug("Cannot compare %s with its folder's listing: %s", name, exc)
        return protocol_dir
    if name in listed:
        return protocol_dir
    for entry in listed:
        candidate = os.path.join(parent, entry)
        try:
            if os.path.samestat(asked, os.lstat(candidate)):
                return candidate
        except OSError:
            continue  # gone since the listing, so not the folder asked for
    return protocol_dir


def rebuild_calls(protocol: str) -> str:
    """Name the calls that build one protocol's stored index.

    Args:
        protocol: The protocol directory's name.

    Returns:
        The ``ivy_index`` call and the shell command. The shell command alone
        for a name that ``ivy_index`` does not take as one protocol's: one that
        is no bare identifier, and ``all``.
    """
    in_a_shell = "`ivy_lsp index <protocol dir>` in a shell"
    if protocol == "all" or identifier_problem("protocol", protocol) is not None:
        return in_a_shell
    return f'ivy_index(protocol="{protocol}"), or {in_a_shell}'


#: How often a build that waits looks whether it was stopped, in seconds.
_STOP_CHECK_SECONDS = 0.5

#: Where a protocol stands in an :class:`IndexJob`, in this order. ``stopped`` is
#: reached from the first two only: an index that is being written is finished.
_WAITING, _READING, _WRITING, _FINISHED = "waiting", "reading", "writing", "finished"
_STOPPED = "stopped"

#: A protocol's place, and the status of its summary, when its index could not be
#: written, or its files not all be read.
_FAILED = "failed"


class IndexBuildStopped(Exception):
    """Raised in a build at the first look after its protocol was stopped."""


class IndexJob:
    """One index build that others can watch, wait for and stop.

    The builder tells it each step, and asks it at the same time whether to go on:
    between files, before the models and before the write. Any thread may read it and
    stop it. A stopped protocol keeps the index it had; one whose index is written,
    or is being written, keeps the new one. Only an end of the process that waits for no
    thread, as a Language Server's or one by a signal, can still cut a write: the index
    from before stays then, or none is stored.

    It keeps its **Progress record** under :attr:`job_id`, and in a build of all
    protocols one more for each protocol that was begun, ``index:<protocol>``.
    """

    def __init__(
        self,
        workspace_root: str,
        protocols: Iterable[str],
        *,
        every: bool = False,
        fast: bool = False,
        force: bool = False,
    ) -> None:
        """Begin the job, before its build waits for the build lock.

        Args:
            workspace_root: The root whose protocols are built.
            protocols: The names of the protocols to build.
            every: Whether this is a build of all protocols.
            fast: How its builder reads, for a call that joins it.
            force: The same.
        """
        self.workspace_root = workspace_root
        self.every = every
        self.fast = fast
        self.force = force
        self._changed = threading.Condition()
        self._places: Dict[str, str] = dict.fromkeys(protocols, _WAITING)
        self._stopped_whole = False
        self._reading: Optional[Tuple[str, str]] = None
        self._began = False
        self._summaries: List[dict] = []
        self._error: Optional[Exception] = None
        self._ended = False
        self.job_id = "index:all" if every else f"index:{next(iter(self._places))}"
        self._tokens = {
            self.job_id: progress.begin(
                self.job_id,
                "job",
                self.job_id,
                phase="queued",
                detail=self.how_far,
                run_clock=True,
            )
        }

    # -- What a watcher asks ------------------------------------------------

    def how_far(self) -> str:
        """Say in one phrase how far the build is."""
        from ivy_lsp.core.parsing.parser_session import build_lock_holder

        holder = build_lock_holder()
        with self._changed:
            places = list(self._places.values())
            stopped = self._named(_STOPPED)
            parts = []
            if self.every:
                done = places.count(_FINISHED)
                parts.append(f"{done} of {len(places)} protocols done")
            if stopped:
                parts.append(f"stopped: {', '.join(stopped)}")
            parts.extend(
                f"{one['protocol']} failed: {one['errors'][0]}"
                for one in self._summaries
                if one["status"] == _FAILED
            )
            if self._reading is not None:
                protocol, what = self._reading
                parts.append(f"{protocol}: {what}" if self.every else what)
            elif not self._began and not self._ended:
                behind = f", behind {holder[0]}" if holder is not None else ""
                parts.append(f"waiting for the build lock{behind}")
            elif not parts:
                parts.append(
                    self._summaries[0]["status"] if self._summaries else "starting"
                )
            return "; ".join(parts)

    def builds(self, protocol: Optional[str]) -> bool:
        """Whether the build will still give *protocol* an index, or each if None."""
        with self._changed:
            if protocol is None:
                return self.every and not self._ended and not self._named(_STOPPED)
            place = self._places.get(protocol)
            return not self._ended and place in (_WAITING, _READING, _WRITING)

    def answered(self, protocol: Optional[str]) -> bool:
        """Whether the summary of *protocol* stands, or every one if None.

        One protocol of a build of all has its answer before the others end. A build
        that failed has answered too: :meth:`summaries` raises.
        """
        with self._changed:
            if self._ended or not self.every or protocol is None:
                return self._ended
            return any(s["protocol"] == protocol for s in self._summaries)

    def summaries(self, protocol: Optional[str] = None) -> List[dict]:
        """Return the summaries so far, those of *protocol* alone if one is named.

        Raises:
            Exception: What the build raised, once it has ended by it.
        """
        with self._changed:
            if self._error is not None:
                raise self._error
            return [s for s in self._summaries if protocol in (None, s["protocol"])]

    def finished(self) -> List[str]:
        """Name the protocols that a stop leaves with a fresh index.

        A refused one is finished too, but it keeps an index that is not fresh.
        """
        with self._changed:
            return self._named(_WRITING) + [
                one["protocol"]
                for one in self._summaries
                if one["status"] in ("ok", "skipped_fresh")
            ]

    def stop(self, protocol: Optional[str] = None) -> List[str]:
        """End the build of *protocol*, or of each one that is not finished.

        It returns at once. The builder reads the files it has begun to their end.

        Args:
            protocol: The one protocol to stop; None stops the whole build.

        Returns:
            The protocols that get no new index by this call.
        """
        with self._changed:
            stopped = [
                name
                for name, place in self._places.items()
                if protocol in (None, name) and place in (_WAITING, _READING)
            ]
            self._places.update(dict.fromkeys(stopped, _STOPPED))
            if stopped and (
                protocol is None or set(self._places.values()) == {_STOPPED}
            ):
                self._stopped_whole = True
            self._changed.notify_all()
            return stopped

    # -- What the builder tells ---------------------------------------------

    def stopped_whole_within(self, seconds: float) -> bool:
        """Wait at most *seconds* for a stop of the whole build; say if it came."""
        with self._changed:
            return self._changed.wait_for(lambda: self._stopped_whole, seconds)

    def begin(self) -> None:
        """Mark the build as running: it holds the build lock."""
        with self._changed:
            self._began = True
        progress.update(self.job_id, phase="running", token=self._tokens[self.job_id])

    def step(self, protocol: str, what: str) -> None:
        """Note what the build of *protocol* does next.

        Args:
            protocol: The protocol being built.
            what: The step, as :meth:`how_far` shows it.

        Raises:
            IndexBuildStopped: The protocol was stopped.
        """
        self._move(protocol, _READING, what)
        record_id = f"index:{protocol}"
        if record_id not in self._tokens:
            self._tokens[record_id] = progress.begin(
                record_id, "job", record_id, extra={"part_of": self.job_id}
            )
        if self.every:
            progress.update(record_id, detail=what, token=self._tokens[record_id])

    def write(self, protocol: str) -> None:
        """Note that *protocol*'s index is written now: no stop reaches it any more.

        Raises:
            IndexBuildStopped: The protocol was stopped.
        """
        self._move(protocol, _WRITING, "writing its index")

    def finish(self, summary: dict) -> None:
        """Take the summary of a protocol, whatever became of its build."""
        protocol, status = summary["protocol"], summary["status"]
        with self._changed:
            self._reading = None
            self._summaries.append(summary)
            if self._places.get(protocol) != _STOPPED:
                self._places[protocol] = _FAILED if status == _FAILED else _FINISHED
        if self.every and f"index:{protocol}" in self._tokens:
            phase = {_STOPPED: "cancelled", _FAILED: "failed"}.get(status, "done")
            detail = summary["errors"][0] if status == _FAILED else status
            self._close(f"index:{protocol}", phase, detail)

    def end(self, result: List[dict] | Exception) -> None:
        """End the job with the summaries of its build, or with what it raised."""
        raised = isinstance(result, Exception)
        with self._changed:
            self._reading = None
            if raised:
                self._error = result
            else:
                self._summaries = result
            self._ended = True
            phase = "failed" if self._named(_FAILED) else "done"
            if self._stopped_whole:
                phase = "cancelled"
        if raised:
            why = f"{type(result).__name__}: {result}"
            for record_id, token in self._tokens.items():
                progress.finish(record_id, "failed", detail=why, token=token)
        else:
            self._close(self.job_id, phase, self.how_far())

    def _close(self, record_id: str, phase: str, detail: str) -> None:
        progress.finish(record_id, phase, detail=detail, token=self._tokens[record_id])

    def _move(self, protocol: str, place: str, what: str) -> None:
        with self._changed:
            if self._stopped_whole or self._places.get(protocol) == _STOPPED:
                self._places[protocol] = _STOPPED
                raise IndexBuildStopped(protocol)
            self._places[protocol] = place
            self._reading = (protocol, what)

    def _named(self, place: str) -> List[str]:
        return [name for name, now in self._places.items() if now == place]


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
        job: Optional[IndexJob] = None,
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
            allow_tier_downgrade: Permit a ``fast`` build, or one the
                ``force_tier`` setting holds below the parser, to replace
                an existing ``ast`` index.  Default ``False``, which refuses
                the write instead -- see :meth:`build_protocol`.
            job: Told how far the build is, and asked whether it was stopped.
                Without one a build runs to its end.
        """
        self.workspace_root = os.path.abspath(workspace_root)
        self.workspace_config = workspace_config
        self.fast = fast
        self.force = force
        self.workers = max(1, workers)
        self.allow_tier_downgrade = allow_tier_downgrade
        self.job = job
        # Reset per protocol in build_protocol, so build_all cannot report one
        # protocol's fallback against the next protocol's summary.
        self._execution_mode = EXEC_SEQUENTIAL
        self._fallback_reason: Optional[str] = None
        # Whether on_complete has run since the build went on to its last protocol.
        self._completed = False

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
        manifest = read_manifest(index_dir)
        return None if manifest is None else manifest.get("default_parse_tier")

    def finds_sources(self, protocol_dir: str) -> bool:
        """Say whether a build of a protocol finds a file to index.

        The search is :func:`build_finds_sources`. A protocol in which it finds none
        builds ``empty``: no index is written for it, and one that it holds stays as
        it is.

        Args:
            protocol_dir: The protocol directory.

        Returns:
            What the search says. A protocol whose build fails, as a marker that holds
            its layers, or may, is faulty or passed over (:func:`layers_of_a_protocol`),
            counts as one to build all the same: that build names the marker. A fault
            in what a marker excludes fails no build (:func:`workspace_exclude_paths`).
        """
        return build_finds_sources(protocol_dir, self.workspace_root)

    def protocols_to_build(self) -> List[str]:
        """List the protocol directories that a build of all protocols builds.

        Returns:
            Their absolute paths: each one with an ``.ivy`` file, and each one in
            which a folder that cannot be read may hold some.
        """
        return [
            protocol_dir
            for protocol_dir in protocol_directories(self.workspace_root)
            if has_ivy_sources(protocol_dir) or self._search(protocol_dir)[1]
        ]

    def _search(self, protocol_dir: str) -> Tuple[List[str], List[OSError]]:
        """Search a protocol's files as its build does.

        Args:
            protocol_dir: The protocol directory.

        Returns:
            The files, and the error of each folder that could not be read and may
            hold some.
        """
        from ivy_lsp.core.indexer.include_resolver import IncludeResolver

        resolver = IncludeResolver(
            self.workspace_root,
            exclude_paths=list(workspace_exclude_paths(self.workspace_root)),
        )
        unread: List[OSError] = []
        return resolver.find_all_ivy_files(root=protocol_dir, unread=unread), unread

    def _create_protocol_resolver(self, protocol_dir: str) -> Optional[tuple]:
        """Create an IncludeResolver with staging for *protocol_dir*.

        Returns ``(resolver, ivy_files, unread)`` on success, or ``None``
        when no ``.ivy`` files are found after staging. ``unread`` holds the error of
        each folder that the search could not read, as :meth:`_search` gives it.
        It leaves out what any marker of the workspace excludes, not a list the
        configuration was given: every reader of the workspace reads this index.
        """
        from ivy_lsp.core.indexer.include_resolver import IncludeResolver

        protocol_rel = os.path.relpath(protocol_dir, self.workspace_root)
        layers = layers_of_a_protocol(protocol_dir, self.workspace_config)

        resolver = IncludeResolver(
            workspace_root=self.workspace_root,
            exclude_paths=list(workspace_exclude_paths(self.workspace_root)),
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
        unread: List[OSError] = []
        ivy_files = resolver.find_all_ivy_files(root=protocol_dir, unread=unread)
        if not ivy_files and not unread:
            return None
        return resolver, ivy_files, unread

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
        and every protocol has no protocol-relative path that a copy of the
        workspace keeps, so it is left out, and one WARNING per build names what
        was left out.

        Paths are relative to the protocol directory, so another protocol's
        file reads ``../quic/...``, also when that protocol's folder is a link,
        and a standard-library file inside the workspace root
        ``../../ivy/include/1.7/...``, whatever link leads there too. The
        resolver answers with real paths, so they are taken against the
        directory's real path.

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
        links = linked_protocol_folders(self.workspace_root)
        library_dir = self._library_dir(resolver)
        other_protocols = [
            real
            for real in map(os.path.realpath, protocol_directories(self.workspace_root))
            if real != protocol_real
        ]

        def _inside(path: str, directory: str) -> bool:
            return path.startswith(directory + os.sep)

        def _named_from_protocol(target: str) -> Optional[str]:
            # None for a file that is left out. A library file keeps its real path,
            # by which _library_closure names it.
            in_library = library_dir is not None and _inside(target, library_dir)
            if not in_library and not _inside(target, protocol_real):
                linked = linked_folder_of(target, self.workspace_root, links)
                if linked is not None:
                    folder, place = linked
                    parent, name = os.path.split(os.path.join(root_real, place))
                    # Only the link itself stays: the folder of every protocol can
                    # be one too, and the two protocols then lie side by side in it.
                    target = os.path.join(
                        os.path.realpath(parent), name, os.path.relpath(target, folder)
                    )
                elif not _inside(target, root_real):
                    return None
            return os.path.relpath(target, protocol_real)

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
                target_rel = _named_from_protocol(target)
                if target_rel is None:
                    left_out.setdefault(target, from_rel)
                    continue
                include_graph.add_edge(from_rel, target_rel)
                if _inside(target, protocol_real) or target_rel in foreign_files:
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

        No library declaration is stored from a library outside the workspace
        root: it has no place of its own there, and the include graph names its
        files only where a protocol's link leads to them.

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
        requirements_map: Dict[str, dict],
        scopes: Dict,
        include_graph: Any,
        symbols_map: Dict[str, list],
        manifest_files: Dict[str, dict],
        library_rows: LibraryRows,
        library_files: Dict[str, str],
    ) -> tuple:
        """Build the optional SemanticModel and ScopedRequirementModel.

        The semantic model's calls are wired with each file's File scope, from
        the test *scopes* and the *include_graph* (:func:`file_scope_of`). Its
        module-copy step also reads the stored library declarations
        (*library_rows*, the text of each from *library_files*), for their
        ``module`` declarations only, so a protocol file's copy of a library
        module gives its body's calls. Library rows exist only for the
        library files that protocol files parsed at Tier 1 reach. A library
        file with no real path in *library_files*, whose text cannot be read,
        or whose rows cannot be read back is left out, with a WARNING. No
        library row becomes a node.

        Returns ``(semantic_model, requirement_graph)``; either may be ``None``.
        """
        semantic_model = None
        try:
            from ivy_lsp.core.parsing.symbols import IvySymbol
            from ivy_lsp.core.semantic.model_builder import (
                PrecomputedFileData,
                build_semantic_model,
            )
            from ivy_lsp.infra.utils.folder_exclusion import path_in_workspace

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
                    symbols=syms, tier_used=tier_num
                )

            # Keyed as file_scope_of names a library file: the protocol-relative
            # path joined to protocol_dir, normalized.
            library: Dict[str, Tuple[str, List[IvySymbol]]] = {}
            for rel_path, rows in library_rows.stored().items():
                real_path = library_files.get(rel_path)
                if real_path is None:
                    logger.warning(
                        "Library file %s has stored rows but no real path; its "
                        "modules are not read for %s's module copies",
                        rel_path,
                        protocol,
                    )
                    continue
                # _library_source logs a file it cannot read.
                text = _library_source(real_path)
                if text is None:
                    continue
                try:
                    symbols = [IvySymbol.from_dict(row) for row in rows]
                except Exception as exc:
                    logger.warning(
                        "Cannot read back the stored rows of library file %s; "
                        "its modules are not read for %s's module copies: %s",
                        rel_path,
                        protocol,
                        exc,
                    )
                    continue
                library[os.path.normpath(os.path.join(protocol_dir, rel_path))] = (
                    text,
                    symbols,
                )

            # The protocol's place in the workspace, not where its folder's link leads.
            place = os.path.join(
                self.workspace_root,
                path_in_workspace(protocol_dir, self.workspace_root),
            )
            semantic_model = build_semantic_model(
                root=protocol_dir,
                find_files_fn=_find_files,
                include_resolver=resolver.resolve,
                precomputed_extractions=precomputed,
                holder="index",
                scope_of=file_scope_of(scopes.values(), include_graph, protocol_dir),
                library_files=library,
                exclude_paths=[
                    os.path.relpath(os.path.join(self.workspace_root, p), place)
                    for p in resolver.exclude_paths
                ],
            )
        except Exception as exc:
            logger.warning("Semantic model build failed for %s: %s", protocol, exc)

        requirement_graph = None
        try:
            from ivy_lsp.core.analysis.requirement_graph import (
                RequirementNode,
                StateWrite,
            )
            from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel
            from ivy_lsp.core.parsing.symbols import IvySymbol
            from ivy_lsp.infra.utils.path_normalize import remap_node_id

            # Built on the files' places under the workspace root, which name each
            # node's protocol, then stored with their protocol-relative names.
            req_graph = ScopedRequirementModel(self.workspace_root)
            rows: List[IvySymbol] = []
            for rel_path, stored in requirements_map.items():
                path = os.path.join(protocol_dir, rel_path)
                nodes = []
                for req_dict in stored["requirements"]:
                    try:
                        node = RequirementNode.from_dict(req_dict)
                    except Exception as exc:
                        logger.warning(
                            "Skipped a malformed requirement entry from %s in "
                            "protocol %s: %s",
                            rel_path,
                            protocol,
                            exc,
                        )
                        continue
                    node.id = remap_node_id(node.id, node.file, path)
                    node.file = path
                    nodes.append(node)
                writes = []
                for write_dict in stored["writes"]:
                    try:
                        writes.append(StateWrite.from_dict(write_dict, path))
                    except Exception as exc:
                        logger.warning(
                            "Skipped a malformed assignment entry from %s in "
                            "protocol %s: %s",
                            rel_path,
                            protocol,
                            exc,
                        )
                req_graph.add_file_requirements(path, nodes, writes)
                for row in map(IvySymbol.from_dict, symbols_map.get(rel_path, ())):
                    row.set_file(path)
                    rows.append(row)
            req_graph.wire_symbols(rows)
            req_graph.make_relative(protocol_dir)
            for scope in scopes.values():
                req_graph.register_test_scope(scope)
            requirement_graph = req_graph
        except Exception as exc:
            logger.warning("Requirement graph build failed for %s: %s", protocol, exc)

        return semantic_model, requirement_graph

    # -- The build lock -----------------------------------------------------

    def _take_build_lock(self) -> bool:
        """Wait for the build lock; say whether it was taken.

        A build with a job looks at the lock again and again, so that a stop ends the
        wait. It has no place in the queue: a build that blocks on the lock can overtake
        it, more than once while many of them run. One that takes the lock between the
        look and the turn makes the wait last until it ends, and a build stopped
        meanwhile stops at its first step.

        Returns:
            False when the whole build was stopped before its turn.
        """
        from ivy_lsp.core.parsing.parser_session import (
            acquire_build_lock,
            build_lock_holder,
        )

        if self.job is not None:
            if self.job.stopped_whole_within(0):
                return False
            while build_lock_holder() is not None:
                if self.job.stopped_whole_within(_STOP_CHECK_SECONDS):
                    return False
        acquire_build_lock("index")
        if self.job is not None:
            self.job.begin()
        return True

    def _under_build_lock(
        self,
        build: Callable[[], _T],
        on_complete: Optional[Callable[[], None]],
        what: str,
    ) -> _T:
        """Run *build*, then *on_complete*, holding the process-wide build lock.

        Taken once per build, at its outermost entry, with holder ``index``
        (68 Q11).  The lock is not re-entrant: *build* must never reach
        :meth:`build_protocol` or :meth:`build_all`.  Released on every path.

        A build that was stopped as it waited for its turn runs *build* without the
        lock and without *on_complete*: each protocol only gets its ``stopped``
        summary.

        Args:
            build: The unlocked build body. It calls *on_complete* itself after
                each index it writes (:meth:`_run_on_complete`).
            on_complete: Called here after *build* returns, unless the last thing
                it did was to write an index: another process may have written one
                since. Either way it runs before the lock is released, so a build
                queued behind this one sees what it did (``ivy_index`` reloads its
                workspace context and invalidates the model caches here).  Not
                called when *build* raises.  It runs holding the build lock, so it
                must never wait on a gated builder (``get``, ``get_or_wait``,
                ``wait_for_active``): that builder is queued behind this build.  A
                raise from it is logged at WARNING and the build's result is still
                returned.
            what: Names the build in that WARNING.

        Returns:
            What *build* returned.
        """
        from ivy_lsp.core.parsing.parser_session import release_build_lock

        self._completed = False
        if not self._take_build_lock():
            return build()
        try:
            result = build()
            if not self._completed:
                self._run_on_complete(on_complete, what)
            return result
        finally:
            release_build_lock()

    def _run_on_complete(
        self, on_complete: Optional[Callable[[], None]], what: str
    ) -> None:
        """Let *on_complete* take in what was written; the caller holds the lock."""
        self._completed = True
        if on_complete is None:
            return
        try:
            on_complete()
        except Exception:
            logger.warning(
                "Index build of %s: its on_complete callback raised; "
                "what was built stands, and the build goes on",
                what,
                exc_info=True,
            )

    # -- Public API ---------------------------------------------------------

    def build_protocol(
        self,
        protocol_dir: str,
        *,
        on_complete: Optional[Callable[[], None]] = None,
    ) -> dict:
        """Build ``.ivy-index/`` for a single protocol directory.

        Holds the build lock for the whole build (:meth:`_under_build_lock`). It builds
        whatever folder it is given: a caller asks :func:`second_name_refusal` first,
        as a build under a second name makes the index of the name that counts refused.

        Args:
            protocol_dir: The protocol directory to index.
            on_complete: Called inside the build lock after the build returns.

        Returns:
            Summary dict with protocol name, file count, test count,
            timing, and any errors encountered.  ``status`` is ``stopped`` when
            the builder's job was stopped: nothing was written. It is ``failed``
            when a file of the index could not be written, and when a folder of the
            protocol could not be read: its index would lack files that no reader
            misses. So it is when a marker that holds the protocol's layers, or may
            hold them, is faulty or passed over (:func:`layers_of_a_protocol`).
            ``errors`` begins with the reason
            (:class:`~ivy_lsp.lsp.index_writer.IndexNotWritten`).
        """
        protocol_dir = listed_protocol_dir(protocol_dir)
        return self._under_build_lock(
            lambda: self._build_unless_stopped(protocol_dir, on_complete),
            on_complete,
            os.path.basename(protocol_dir),
        )

    def _step(self, protocol: str, what: str) -> None:
        """Tell the job what is done next; raises :class:`IndexBuildStopped`."""
        if self.job is not None:
            self.job.step(protocol, what)

    def _read_in_turn(
        self,
        protocol: str,
        filepaths: List[str],
        read: Callable[[str], FileExtractionResult],
    ) -> List[FileExtractionResult]:
        """Read files one after the other; a stop ends it between two of them."""
        results: List[FileExtractionResult] = []
        for filepath in filepaths:
            self._step(protocol, f"{len(results)} of {len(filepaths)} files read")
            results.append(read(filepath))
        return results

    def _fresh_summary(self, protocol_dir: str) -> Optional[dict]:
        """The summary of a protocol whose index is fresh, or None."""
        status = self.check_status(protocol_dir)
        if status["status"] != "fresh":
            return None
        protocol = os.path.basename(protocol_dir)
        logger.info(
            "Skipping %s: index is fresh (%d files)", protocol, status["total_files"]
        )
        return {
            "protocol": protocol,
            "files": status["total_files"],
            "tests": 0,
            "elapsed_ms": 0.0,
            "status": "skipped_fresh",
        }

    def _unread_summary(
        self,
        protocol_dir: str,
        found: Optional[Tuple[List[str], List[OSError]]] = None,
    ) -> Optional[dict]:
        """The ``failed`` summary of a protocol with a folder that cannot be read.

        None when the build's search reads every folder. *found* is what
        :meth:`_search` gives, when the caller has it.
        """
        t0 = time.monotonic()
        files, unread = found or self._search(protocol_dir)
        if not unread:
            return None
        protocol = os.path.basename(protocol_dir)
        told = cannot_be_read(unread)
        return self._not_written(protocol, told, t0, files_available=len(files))

    @staticmethod
    def _not_written(protocol: str, why: str, t0: float, **counts: int) -> dict:
        """The ``failed`` summary of a build, begun at *t0*, that wrote nothing."""
        error = (
            f"The index was not written. {why.rstrip('.')}. "
            "The stored index from before is kept, if there was one."
        )
        logger.error("[%s] %s", protocol, error)
        return {
            "protocol": protocol,
            "files": 0,
            **counts,
            "tests": 0,
            "elapsed_ms": round((time.monotonic() - t0) * 1000, 1),
            "status": _FAILED,
            "errors": [error],
        }

    def _build_unless_stopped(
        self,
        protocol_dir: str,
        on_complete: Optional[Callable[[], None]],
        *,
        skip_fresh: bool = False,
    ) -> dict:
        """Build one protocol, or say that it was stopped; the caller holds the lock.

        Args:
            protocol_dir: As :meth:`_build_protocol_unlocked` takes it.
            on_complete: Called when an index was written, before the job has the
                summary: a call that waits for this protocol alone then finds the
                new index in use. An index that is fresh is taken in at the end of
                the whole build only, as each call loads every stored index anew. If
                another process wrote it meanwhile, an MCP process loads it before
                its next tool call (``McpServerState.follow_workspace_files``).
            skip_fresh: Leave an index that is fresh as it is.

        Returns:
            The summary dict :meth:`build_protocol` returns.
        """
        protocol = os.path.basename(protocol_dir)
        t0 = time.monotonic()
        self._completed = False
        try:
            self._step(protocol, "looking at its files")
            why = way_out(stored_index_path(protocol_dir))
            if why is not None:
                # The write refuses it too, but only once every file is read.
                summary = self._not_written(protocol, why, t0)
            else:
                # Asked before the status: a fresh index says nothing of a folder that
                # was closed when it was built.
                summary = self._unread_summary(protocol_dir)
            if summary is None and skip_fresh:
                summary = self._fresh_summary(protocol_dir)
            if summary is None:
                summary = self._build_protocol_unlocked(protocol_dir)
        except FaultyMarker as exc:
            summary = self._not_written(protocol, str(exc), t0)
        except IndexBuildStopped:
            logger.info("Index build of %s was stopped; nothing was written", protocol)
            summary = {
                "protocol": protocol,
                "files": 0,
                "tests": 0,
                "elapsed_ms": round((time.monotonic() - t0) * 1000, 1),
                "status": _STOPPED,
            }
        if summary["status"] == "ok":
            self._run_on_complete(on_complete, protocol)
        if self.job is not None:
            self.job.finish(summary)
        return summary

    def _build_protocol_unlocked(self, protocol_dir: str) -> dict:
        """Build one protocol's ``.ivy-index/``; the caller holds the build lock.

        Args:
            protocol_dir: The protocol directory's absolute path, as listed
                (:func:`listed_protocol_dir`).

        Returns:
            The summary dict :meth:`build_protocol` returns.
        """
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
            summary = self._unread_summary(protocol_dir)
            if summary is not None:
                return summary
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
        resolver, ivy_files, unread = result
        if unread:
            # Closed since the look before the build.
            return self._unread_summary(protocol_dir, (ivy_files, unread))

        logger.info("Found %d .ivy files for protocol %s", len(ivy_files), protocol)

        # -- 2-4. Parse files, collect artifacts ---------------------------
        manifest_files: Dict[str, dict] = {}
        symbols_map: Dict[str, list] = {}
        includes_raw: Dict[str, List[str]] = {}
        exports_map: Dict[str, dict] = {}
        requirements_map: Dict[str, dict] = {}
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

        # The force_tier setting, when it starts below the parser (2 or 3).
        # A fast build reads by its own rule and ignores it. Read once here: the
        # label below and each file's extraction, in a worker too, take this value.
        setting = get_config().force_tier
        forced_tier = setting if setting > 1 else None
        start_tier = 0 if self.fast else setting
        if self.fast:
            default_tier = TIER_LEXER
        else:
            default_tier = _tier_label(forced_tier or 1)
        # A forced build reads every file again, so no row an earlier build read
        # by the parser, and no parse error it met, stands under this label.
        read_every_file = self.force or (forced_tier is not None and not self.fast)

        # -- Load existing index cache from .ivy-index/ --------------------
        from ivy_lsp.lsp.index_cache import (
            CachedIndex,
            classify_files,
            load_cached_index,
        )

        index_dir_existing = os.path.join(protocol_dir, ".ivy-index")
        cached = (
            load_cached_index(index_dir_existing)
            if not read_every_file
            else CachedIndex()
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
            force=read_every_file,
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
                force_tier=start_tier,
            )
        else:
            extraction_results = self._read_in_turn(
                protocol,
                files_to_extract,
                lambda filepath: _extract_one_file(
                    filepath=filepath,
                    protocol_dir=protocol_dir,
                    resolver_config=resolver_config,
                    fast=self.fast,
                    parser_timeout=None,
                    precomputed_sha=sha_for_file.get(filepath, ""),
                    library_dir=library_dir,
                    force_tier=start_tier,
                ),
            )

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
            requirements_map[rel_path] = {
                "requirements": file_result.requirements,
                "writes": file_result.writes,
            }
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
                "Cache hit rate for %s: %d/%d files (%.1f%%) — %d "
                "parsed, %d from cache",
                protocol,
                cache_hits,
                total_processed,
                hit_pct,
                cache_misses,
                cache_hits,
            )

        # -- 5. Build the include graph as the server resolves it ----------
        self._step(protocol, "putting its files together")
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
        self._step(protocol, "building its models")
        semantic_model, requirement_graph = self._build_models(
            protocol_dir,
            protocol,
            resolver,
            ivy_files,
            requirements_map,
            scopes,
            include_graph,
            symbols_map,
            manifest_files,
            library_rows,
            library_files,
        )

        # -- 10. Write output to .ivy-index/ --------------------------------
        from ivy_lsp.core.parsing.tiered_extractor import tier1_available
        from ivy_lsp.lsp.index_writer import IndexNotWritten, write_index_artifacts

        index_dir = os.path.join(protocol_dir, ".ivy-index")

        # Build manifest. default_parse_tier is policy (fast or not, or the
        # force_tier setting); it is deliberately kept separate from
        # tier1_available, which is capability (whether the ivy parser is
        # importable in this builder process) -- a fast build's policy choice
        # must not be conflated with what the process could actually do.
        manifest = {
            "version": INDEX_FORMAT_VERSION,
            "protocol": protocol,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "builder_version": _BUILDER_VERSION,
            "default_parse_tier": default_tier,
            "tier1_available": tier1_available(),
            # The excluded folders this build was given, from the workspace root (one
            # outside it in full); the names every walk skips are not listed.
            "exclude_paths": sorted(set(resolver.exclude_paths)),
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
        #
        # A build the force_tier setting holds below the parser does the same
        # damage, so it is refused too.
        existing_tier = self._existing_default_tier(index_dir)
        if (
            default_tier != TIER_AST
            and existing_tier == TIER_AST
            and not self.allow_tier_downgrade
        ):
            log_text, error_text = _downgrade_refusal(
                self.fast, forced_tier, default_tier
            )
            logger.error("[%s] %s", protocol, log_text)
            return {
                "protocol": protocol,
                "files": len(ivy_files),
                "tests": len(scopes),
                "elapsed_ms": round((time.monotonic() - t0) * 1000, 1),
                "status": "refused_tier_downgrade",
                "errors": [error_text],
                "parse_tiers": None,
                "tier1_failures": None,
            }

        if self.job is not None:
            self.job.write(protocol)
        try:
            write_index_artifacts(
                index_dir=index_dir,
                manifest=manifest,
                symbols_map=symbols_map,
                includes_map=include_graph.to_edges(),
                includes_raw=includes_raw,
                exports_map=exports_map,
                requirements_map=requirements_map,
                semantic_model=(
                    None
                    if semantic_model is None
                    else semantic_model.relative_to(protocol_dir)
                ),
                requirement_graph=requirement_graph,
                library_declarations=library_rows.stored(),
                library_contributions=library_rows.record(library_files),
            )
        except IndexNotWritten as exc:
            logger.error("[%s] %s", protocol, exc, exc_info=True)
            return {
                "protocol": protocol,
                "files": 0,
                "files_available": len(available),
                "tests": 0,
                "elapsed_ms": round((time.monotonic() - t0) * 1000, 1),
                "status": _FAILED,
                "errors": [str(exc), *errors],
            }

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
            # under a `lexer` policy with no parse errors is just a fast build,
            # or one the force_tier setting holds to that tier.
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
        force_tier: Optional[int] = None,
    ) -> List[FileExtractionResult]:
        """Extract multiple files in parallel using a process pool.

        When the system refuses the pool, one of its workers or one of its two threads
        (the one that manages it, the one that feeds its queue), this process reads
        every file itself. When the pool breaks, it reads the files that have no
        result; one whose parse ended its worker is among them.

        Args:
            files_to_extract: Absolute paths to ``.ivy`` files.
            protocol_dir: Protocol directory for relative path computation.
            resolver_config: Serialised resolver config (picklable).
            fast: If ``True``, skip Tier 1 (AST parser) and use Tier 2/3 only.
            parser_timeout: Timeout for the Tier 1 parser lock; ``None`` waits
                the configured ``lock_timeout``.
            sha_for_file: Pre-computed SHA-256 per filepath (avoids double hash).
            library_dir: Passed to each :func:`_extract_one_file`.
            force_tier: Passed to each :func:`_extract_one_file`.

        Returns:
            List of :class:`FileExtractionResult`, one per input file.
            Failed workers produce results with ``error`` set.

        Raises:
            IndexBuildStopped: The protocol was stopped. The files that a worker had
                begun are read; the others are dropped.
        """
        import concurrent.futures

        protocol = os.path.basename(protocol_dir)
        # A pool with nobody to stop it is waited for without a look in between.
        look_every = None if self.job is None else _STOP_CHECK_SECONDS
        sha_map = sha_for_file or {}
        results: Dict[str, FileExtractionResult] = {}

        def read_here(filepaths: List[str]) -> List[FileExtractionResult]:
            return self._read_in_turn(
                protocol,
                filepaths,
                lambda fp: _extract_one_file(
                    fp,
                    protocol_dir,
                    resolver_config,
                    fast,
                    parser_timeout,
                    precomputed_sha=sha_map.get(fp, ""),
                    library_dir=library_dir,
                    force_tier=force_tier,
                ),
            )

        before_workers_start()
        parent_path = list(sys.path)
        # Each worker records its Ivy install against this process's
        # canonical root, so a child importing another copy is reported.
        canonical_root = canonical_root_for_workers(self.workspace_root)

        try:
            # Spawn, never fork: a worker forked from the threaded language
            # server can inherit a held lock and hang, and the server then
            # never exits.
            with (
                concurrent.futures.ProcessPoolExecutor(
                    max_workers=self.workers,
                    mp_context=multiprocessing.get_context("spawn"),
                    initializer=_worker_init,
                    initargs=(parent_path, canonical_root),
                ) as executor,
                no_worker_left(executor),
            ):
                future_to_path = {}
                for filepath in files_to_extract:
                    try:
                        future = submit_to_pool(
                            executor,
                            _extract_one_file,
                            filepath=filepath,
                            protocol_dir=protocol_dir,
                            resolver_config=resolver_config,
                            fast=fast,
                            parser_timeout=parser_timeout,
                            precomputed_sha=sha_map.get(filepath, ""),
                            library_dir=library_dir,
                            force_tier=force_tier,
                        )
                    except concurrent.futures.BrokenExecutor:
                        # A broken pool takes no more files.
                        break
                    future_to_path[future] = filepath

                for future, filepath in future_to_path.items():
                    ended = False
                    while not ended:
                        read = sum(one.done() for one in future_to_path)
                        self._step(
                            protocol, f"{read} of {len(files_to_extract)} files read"
                        )
                        ended = wait_in_pool(executor, future, look_every)
                    rel_path = os.path.relpath(filepath, protocol_dir)
                    try:
                        results[filepath] = future.result()
                    except concurrent.futures.BrokenExecutor as exc:
                        # No result: the file is read below.
                        logger.debug("Pool broke before %s was read: %s", rel_path, exc)
                    except Exception as exc:
                        logger.warning("Worker failed for %s: %s", rel_path, exc)
                        # Produce a minimal error result so the caller can
                        # record the failure in the manifest.
                        results[filepath] = FileExtractionResult(
                            rel_path=rel_path,
                            manifest_entry=_error_manifest_entry(),
                            error=f"worker error: {rel_path}: {exc}",
                        )
        except POOL_REFUSALS as exc:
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
            return read_here(files_to_extract)

        unread = [fp for fp in files_to_extract if fp not in results]
        if unread:
            logger.warning(
                "The process pool broke and gave no result for %d of %d files; "
                "reading them one by one",
                len(unread),
                len(files_to_extract),
            )
        return [*results.values(), *read_here(unread)]

    def build_all(
        self, *, on_complete: Optional[Callable[[], None]] = None
    ) -> List[dict]:
        """Build every protocol directory that :meth:`protocols_to_build` lists.

        Holds the build lock once for every protocol (:meth:`_under_build_lock`);
        each protocol runs the unlocked body, never the locking
        :meth:`build_protocol`.

        Args:
            on_complete: Called inside the build lock after each protocol whose
                index was written, and once at the end when the last one's was not.

        Returns:
            List of summary dicts (one per protocol). A protocol whose build raises
            gets a ``failed`` one, and the next protocol is built.
        """
        return self._under_build_lock(
            lambda: self._build_all_unlocked(on_complete), on_complete, "all protocols"
        )

    def _build_all_unlocked(
        self, on_complete: Optional[Callable[[], None]]
    ) -> List[dict]:
        """Build every protocol of the workspace; the caller holds the build lock.

        Args:
            on_complete: As :meth:`_build_unless_stopped` takes it.

        Returns:
            The summary dicts :meth:`build_all` returns.
        """
        summaries: List[dict] = []
        to_build = self.protocols_to_build()
        for candidate in protocol_directories(self.workspace_root):
            # A source-less directory is neither built nor reported.
            if candidate not in to_build:
                logger.info(
                    "Skipping %s: no .ivy sources (empty)", os.path.basename(candidate)
                )
                continue

            t0 = time.monotonic()
            try:
                summary = self._build_unless_stopped(
                    candidate, on_complete, skip_fresh=not self.force
                )
            except Exception as exc:
                # One protocol's fault takes no other protocol's build away.
                protocol = os.path.basename(candidate)
                logger.error(
                    "[%s] The build of its index failed; the build of the other "
                    "protocols goes on",
                    protocol,
                    exc_info=True,
                )
                summary = {
                    "protocol": protocol,
                    "files": 0,
                    "tests": 0,
                    "elapsed_ms": round((time.monotonic() - t0) * 1000, 1),
                    "status": _FAILED,
                    "errors": [f"The build failed. {type(exc).__name__}: {exc}"],
                }
                if self.job is not None:
                    self.job.finish(summary)
            summaries.append(summary)

        return summaries

    def check_status(self, protocol_dir: str) -> dict:
        """Check staleness of existing index without rebuilding.

        A second name for another protocol's folder reads ``stale_major`` too: the
        one index in that folder serves the other name, and no build changes that.

        An index that the engine refuses to load, for its format or because it
        was built for a protocol of another name, reads ``stale_major``, with
        every stored file counted as changed, so a build of all protocols
        rebuilds it.

        The status is that of the name given. A caller that prints it passes the
        path through :func:`listed_protocol_dir` first. One that goes on to use
        the name as a scope must not: on a disk that ignores letter case, no index
        and no scope is named ``BGP``, and ``fresh`` would vouch for a scope that
        holds nothing.

        Args:
            protocol_dir: The protocol directory whose ``.ivy-index/`` to check.

        Returns:
            Dict with protocol, status, changed_files, total_files. ``empty`` for a
            protocol without sources, and for one without a stored file in whose
            folder a build finds no source (:func:`build_finds_sources`). For a
            refused index alone, also ``refusal``, :data:`CORRUPT_MANIFEST` or
            :func:`stored_index_refusal`'s text; for one with a folder of its own
            that is excluded since, or no longer, ``stale_major`` whatever its files
            say, ``reason``, :func:`excluded_folders_changed`'s text. Both have
            ``rebuild_with``, the calls that build it again, left out when a build
            finds no file to index (:meth:`finds_sources`). Without ``rebuild_with``,
            as no build helps before the cause is gone: the ``refusal`` of a second
            name, :func:`second_name_refusal`'s text, the one of an index folder that
            is a link out of the protocol, and the ``reason`` of an index
            that is missing or lists no file while a folder of the protocol is
            closed, :func:`closed_folders`' text.
        """
        protocol_dir = os.path.abspath(protocol_dir)
        protocol = os.path.basename(protocol_dir)
        index_dir = os.path.join(protocol_dir, ".ivy-index")

        # Source-less comes first, before any manifest is read: a leftover
        # manifest that lists files still describes an empty directory.
        found, scan_errors = scan_for_ivy_sources(protocol_dir)
        if not found and not scan_errors:
            return {
                "protocol": protocol,
                "status": "empty",
                "changed_files": 0,
                "total_files": 0,
            }

        unusable = second_name_refusal(protocol_dir, self.workspace_root) or way_out(
            index_dir
        )
        if unusable is not None:
            return {
                "protocol": protocol,
                "status": "stale_major",
                "changed_files": 0,
                "total_files": 0,
                "refusal": unusable,
            }

        if not os.path.isfile(os.path.join(index_dir, "manifest.json")):
            return self._status_without_files(protocol, protocol_dir)

        manifest = read_manifest(index_dir)
        if manifest is None:
            corrupt = {
                "protocol": protocol,
                "status": "stale_major",
                "changed_files": 0,
                "total_files": 0,
                "refusal": CORRUPT_MANIFEST,
            }
            return self._with_rebuild_calls(corrupt, protocol_dir)

        # An index that is refused is never loaded, so it must be rebuilt
        # however unchanged its sources are. Reading it fresh made a build of
        # all protocols skip it, leaving the protocol with no loadable index.
        refusal = stored_index_refusal(manifest, protocol)
        if refusal is not None:
            stored = len(vouched_files(manifest))
            refused = {
                "protocol": protocol,
                "status": "stale_major",
                "changed_files": stored,
                "total_files": stored,
                "refusal": refusal,
            }
            return self._with_rebuild_calls(refused, protocol_dir)

        if not manifest.get("files"):
            return self._status_without_files(protocol, protocol_dir)

        vouched = vouched_files(manifest)
        total = len(vouched)
        changed = sum(
            change_since_stored(os.path.join(protocol_dir, rel_path), entry) is not None
            for rel_path, entry in vouched.items()
        )

        reason = excluded_folders_changed(manifest, protocol_dir, self.workspace_root)
        if reason is not None:
            outdated = {
                "protocol": protocol,
                "status": "stale_major",
                "changed_files": changed,
                "total_files": total,
                "reason": reason,
            }
            return self._with_rebuild_calls(outdated, protocol_dir)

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

    def _status_without_files(self, protocol: str, protocol_dir: str) -> dict:
        """Grade a protocol with sources whose index is missing or lists no file.

        That is only stale if there is something to index: a build of a protocol
        whose every source is left out of its search writes nothing, so
        ``stale_major`` would never end.
        """
        finds = build_finds_sources(protocol_dir, self.workspace_root)
        status = {
            "protocol": protocol,
            "status": "stale_major" if finds else "empty",
            "changed_files": 0,
            "total_files": 0,
        }
        reason = closed_folders(protocol_dir) if finds else None
        return status if reason is None else {**status, "reason": reason}

    def _with_rebuild_calls(self, status: dict, protocol_dir: str) -> dict:
        """Add ``rebuild_with`` to a status, unless a build finds no file to index."""
        # A reader of the status alone gives the builder no configuration.
        if self.workspace_config is None or self.finds_sources(protocol_dir):
            status["rebuild_with"] = rebuild_calls(status["protocol"])
        return status


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def _not_searched(protocol_dir: str, workspace_root: str) -> Optional[str]:
    """Say, in ``ivy_index``'s words, that no search reads a protocol's folder."""
    folder = path_in_workspace(protocol_dir, workspace_root)
    if os.path.isabs(folder):
        return None  # outside the workspace, so no search of it leaves the folder out
    why = why_not_searched(
        folder, workspace_root, workspace_exclude_paths(workspace_root)
    )
    return None if why is None else f"{folder}/ is not searched: {why}"


def cli_index(args: list) -> int:
    """CLI entry point for ``ivy-lsp index``.

    Parse args:
        - First positional arg: protocol dir (or ``--all`` for all)
        - ``--fast``: use Tier 2 only
        - ``--force``: rebuild even if fresh
        - ``--status``: check staleness without rebuilding

    A folder that no search reads is not built, as ``ivy_index`` refuses its
    protocol; its status is printed, with a warning on stderr. A second name for
    another protocol's folder is not built either.

    Returns:
        0 on success, 1 on error, as when an index could not be written, a status not
        be told or a folder not be read, and when the folder is not searched, not
        there or asked for by a second name.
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
            "Permit --fast, or a build the force_tier setting holds below the "
            "parser, to replace an existing full-parse (ast) index. "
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

    if not os.path.isdir(start_dir):
        print(f"Error: {start_dir} is not a folder", file=sys.stderr)
        return 1

    # The folder that holds protocol-testing/ is the workspace of each protocol in it,
    # as it is for every reader of a stored index. Detection from the protocol's own
    # folder can give another root: it follows a link out of the workspace, and finds
    # no marker or panther_ivy.py above some workspaces' protocols.
    protocols, name = os.path.split(start_dir)
    protocols = listed_protocol_dir(protocols)
    if parsed.protocol_dir and os.path.basename(protocols) == "protocol-testing":
        root = os.path.realpath(os.path.dirname(protocols))
        protocol_dir = os.path.join(root, "protocol-testing", name)
        ws_config = detect_ivy_workspace(root)
    else:
        protocol_dir = start_dir
        ws_config = detect_ivy_workspace(start_dir)
        root = ws_config.workspace_root
    protocol_dir = listed_protocol_dir(protocol_dir)

    if parsed.protocol_dir and not parsed.status:
        left_out = _not_searched(protocol_dir, root) or second_name_refusal(
            protocol_dir, root
        )
        if left_out is not None:
            print(f"Error: {left_out}. No index is built for it.", file=sys.stderr)
            return 1

    builder = IndexBuilder(
        workspace_root=root,
        workspace_config=ws_config,
        fast=parsed.fast,
        force=parsed.force,
        workers=parsed.workers,
        allow_tier_downgrade=parsed.allow_tier_downgrade,
    )

    try:
        if parsed.status:
            code = 0
            for candidate in (
                [protocol_dir] if not parsed.build_all else protocol_directories(root)
            ):
                try:
                    result = builder.check_status(candidate)
                except Exception as exc:
                    # One protocol's fault takes no other protocol's status away.
                    logger.error("The status of %s failed", candidate, exc_info=True)
                    print(f"Error: {candidate}: {exc}", file=sys.stderr)
                    code = 1
                    continue
                left_out = _not_searched(candidate, root)
                if left_out is not None:
                    # The status holds for what is stored, and names no build to run.
                    result.pop("rebuild_with", None)
                    print(
                        f"Warning: {left_out}. A build of this protocol is refused.",
                        file=sys.stderr,
                    )
                print(json.dumps(result, indent=2))
            return code

        if parsed.build_all:
            summaries = builder.build_all()
        else:
            summaries = [builder.build_protocol(protocol_dir)]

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
