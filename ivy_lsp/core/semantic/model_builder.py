"""Shared semantic model builder for LSP and MCP servers.

Extracts the model-building logic that was previously inlined in
``mcp_server._build_model()`` into a reusable function.  Both the
MCP server's lazy model builder and the LSP server's
``AnalysisPipeline`` can delegate to this module to ensure
consistent model construction.
"""

from __future__ import annotations

import os
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Iterable, Mapping, Optional, Sequence

from ivy_lsp.core.semantic.summaries import (
    FileRecord,
    classify_degradation,
    emit_build_summary,
)
from ivy_lsp.infra.config import get_config
from ivy_lsp.infra.observability import get_logger
from ivy_lsp.infra.observability.core import timed_calls

if TYPE_CHECKING:
    from ivy_lsp.core.parsing.symbols import IvySymbol, SymbolReference
    from ivy_lsp.core.semantic.model import SemanticModel

# The tier a file is built at when nothing degraded it (the parser).
_FULL_TIER = 1


@dataclass
class PrecomputedFileData:
    """Pre-computed extraction results for a single .ivy file.

    Produced by the index builder's parallel extraction phase (Phase B)
    and consumed by ``build_semantic_model`` to skip redundant re-extraction.
    """

    symbols: list[dict]
    tier_used: int


logger = get_logger(__name__)


def _merge_variants(
    table: dict[str, list[str]], found: Mapping[str, Sequence[str]]
) -> None:
    """Add one file's variants to the build's table, as both branches read them.

    Each base sort's variants keep the order they were first read in, without
    repeats, so the stored and the live build make one table from one reading.

    Args:
        table: Each base sort's variants, merged over the files read so far.
        found: One file's variants, by base sort.
    """
    for base, variants in found.items():
        merged = table.setdefault(base, [])
        merged.extend(v for v in variants if v not in merged)


def _merge_fields(
    table: dict[str, list[tuple[str, str, Optional[str]]]],
    path: str,
    found: Mapping[str, Sequence[tuple[str, Optional[str]]]],
) -> None:
    """Add one file's field and destructor rows to the build's field table.

    Args:
        table: Each field's and destructor's rows, by qualified name, each as its
            file, its kind and its step sort, merged over the files read so far.
        path: The file's absolute path, as its nodes name it.
        found: The file's rows, by qualified name (``fields_from_rows``).
    """
    for name, rows in found.items():
        table.setdefault(name, []).extend((path, kind, sort) for kind, sort in rows)


def _forced_tier_record(rel_path: str, tier: int) -> Optional[FileRecord]:
    """Record a file the ``force_tier`` setting kept from the parser.

    Args:
        rel_path: The file's workspace-relative path.
        tier: The extraction tier the file was read at.

    Returns:
        The file's ``not_attempted`` record, or ``None`` when the setting does
        not start below the parser.
    """
    setting = get_config().force_tier
    if setting <= _FULL_TIER:
        return None
    detail = f"force_tier is {setting}; the parser was not tried"
    return FileRecord(rel_path, tier, "not_attempted", detail)


def _extraction_record(
    rel_path: str, result: Any, *, tier1_probe: bool, has_resolver: bool
) -> FileRecord:
    """Record why a live extraction ended below the full tier.

    ``TieredExtractor`` keeps the tier-1 failure on ``result.errors``; the
    shared classifier turns it into the record's cause.

    ``skip_tier1`` makes the extractor report ``parser_unavailable`` for every
    file, whichever reason set it, so the builder's own two facts decide which
    detail that was. The parser check runs first.

    Args:
        rel_path: The file's workspace-relative path.
        result: The extractor's result for the file.
        tier1_probe: Whether the one-time ``tier1_available()`` probe passed.
        has_resolver: Whether the build was handed an include resolver.

    Returns:
        The file's degradation record.
    """
    tier = result.tier_used
    if result.parser_unavailable:
        detail = (
            "resolver_unavailable"
            if tier1_probe and not has_resolver
            else "parser_unavailable"
        )
        return FileRecord(rel_path, tier, "not_attempted", detail)
    err = next((e for e in result.errors if e.tier == _FULL_TIER), None)
    if err is not None:
        return classify_degradation(
            rel_path,
            tier,
            error_type=err.error_type,
            errors=[err.message],
            holder=err.holder,
            held_s=err.held_s,
        )
    if tier == 0:
        detail = "no extraction tier produced a result"
    else:
        forced = _forced_tier_record(rel_path, tier)
        if forced is not None:
            return forced
        detail = f"tier {tier} served; no tier-1 error recorded"
    return FileRecord(rel_path, tier, "parse_error", detail)


@timed_calls("build_semantic_model", phase="model", channel="core")
def build_semantic_model(
    root: str,
    find_files_fn: Callable[[str], list[str]],
    include_resolver: Any | None = None,
    precomputed_extractions: dict[str, "PrecomputedFileData"] | None = None,
    file_records: list[FileRecord] | None = None,
    holder: Optional[str] = None,
    scope_of: Optional[Callable[[str], Iterable[str]]] = None,
    library_files: Optional[Mapping[str, tuple[str, list[IvySymbol]]]] = None,
    exclude_paths: Iterable[str] = (),
) -> Optional[Any]:
    """Build a SemanticModel from workspace files.

    Shared between the MCP server's standalone model builder and the
    LSP server's AnalysisPipeline.

    Parameters
    ----------
    root:
        Absolute path to the workspace root directory.
    find_files_fn:
        Callable that takes a root path and returns a list of relative
        ``.ivy`` file paths within the workspace.
    include_resolver:
        Optional resolve callback for the TieredExtractor parser tier.
        Signature: ``(include_name: str, from_file: str) -> Optional[str]``.
        With ``None``, tier 1 is not attempted and live extractions are
        recorded ``not_attempted`` / ``resolver_unavailable``.
    precomputed_extractions:
        Pre-computed extraction results keyed by absolute file path.
        When provided, skips ``TieredExtractor`` and uses deserialized
        symbols instead.  ``None`` falls back to live extraction.  A stored
        file's calls are read from its text: each file's bodies by
        ``extract_references_regex``, then, once every file is read, each
        module copy those files hold by ``extract_copy_references``. A live
        file's references come from its extraction: at Tier 1 from its parse
        (``extract_references_from_ast``), below it from its text, as a stored
        file's. On both builds a file's variants are read from its rows, its
        ``variant`` rows, by ``variants_from_rows``, whatever tier made them,
        and merged over the files into the table :func:`wire_calls` resolves a
        method call on a sort with variants through; its struct field and
        destructor rows, which make no node, by ``fields_from_rows``, into the
        field table a method call's field chain steps through.
    file_records:
        Collector for the build's per-file degradation records, one per
        file in ``find_files_fn``'s list.  Held in memory only: nothing
        here persists them.
    holder:
        Label the parser lock carries during each file's tier-1 parse
        (``semantic_model``, ``index``, ...).  ``None`` uses the thread name.
    scope_of:
        A file's File scope, which its calls are wired with
        (:func:`wire_calls`): given a file's absolute path, the files whose
        declarations a call reaches when its own file declares none.
        ``None``, for a build that has no test scopes, uses each file's own
        transitive include closure, its own ``include`` lines resolved through
        *include_resolver* (the file alone without one).
    library_files:
        The standard-library files whose declarations a stored build keeps,
        each one's source text and stored rows, by absolute path in the form
        the File scope names a file by: *scope_of*'s, or, when *scope_of* is
        ``None``, the include closure's, which names a file the build did not
        read as *include_resolver* answers it, normalized.  Read only by the
        module-copy step, for their ``module`` declarations, so a stored
        file's copy of a library module gives its body's calls; a protocol
        file's declaration of a module name is read before a library file's.
        No library row becomes a node, and no library line is read as a copy.
        ``None`` reads none.
    exclude_paths:
        The folders the search for requirement manifests leaves out, as
        :func:`~ivy_lsp.core.semantic.rfc_annotations.find_manifests` takes
        them: relative to *root*, or absolute.

    Returns:
        SemanticModel or ``None`` when required dependencies are missing
        (logged at WARNING).
    """
    # Import required modules -- narrow ImportError to just these imports
    try:
        from ivy_lsp.core.semantic.model import SemanticModel
        from ivy_lsp.core.semantic.rfc_annotations import (
            find_manifests,
            load_requirement_manifest,
            parse_file_rfc_annotations,
        )
    except ImportError:
        logger.warning(
            "Semantic model unavailable: required modules "
            "(ivy_lsp.core.semantic.model or ivy_lsp.core.semantic.rfc_annotations) "
            "could not be imported. Install ivy-lsp[semantic] to enable "
            "traceability tools.",
            exc_info=True,
        )
        return None

    model = SemanticModel()

    # Load manifests
    for manifest_path in find_manifests(root, exclude_paths=exclude_paths):
        reqs = load_requirement_manifest(manifest_path)
        for req in reqs.values():
            model.add_node(req)

    from ivy_lsp.core.parsing.reference_extraction import (
        extract_copy_references,
        extract_references_regex,
        fields_from_rows,
        variants_from_rows,
    )
    from ivy_lsp.core.parsing.symbol_to_model import populate_model_from_symbols
    from ivy_lsp.core.parsing.symbols import IvySymbol

    # Only create TieredExtractor if we need it (no precomputed data).
    # Lazy-init: even when precomputed data is provided, a file may be
    # missing from the dict (e.g., added after Phase B). The extractor
    # is created on first miss to avoid silently skipping files.
    # Either way it is built once, behind the same one-time capability probe
    # the requirement-graph builder runs, so both record a parser-less
    # process's files as not_attempted / parser_unavailable. With a parser but
    # no include resolver tier 1 is skipped too, and the records say
    # resolver_unavailable instead.
    from ivy_lsp.core.parsing.tiered_extractor import tier1_available
    from ivy_lsp.core.patterns import INCLUDE_RE

    extractor = None
    tier1_probe = tier1_available()

    def _new_extractor() -> Any:
        from ivy_lsp.core.parsing.tiered_extractor import TieredExtractor

        if tier1_probe and include_resolver is None:
            # The build's one summary counts records by cause, so it names
            # not_attempted but not this detail.
            logger.warning(
                "Model: no include resolver (resolver_unavailable); "
                "tier 1 was not attempted for any file"
            )
        return TieredExtractor(
            resolve_callback=include_resolver,
            skip_tier1=not tier1_probe or include_resolver is None,
            holder=holder,
        )

    if precomputed_extractions is None:
        extractor = _new_extractor()

    file_includes: dict[str, list[str]] = {}
    call_references: list[SymbolReference] = []
    # Each sort's variants, merged over the files, for the method calls.
    variants: dict[str, list[str]] = {}
    # Each field's and destructor's rows, by qualified name, for their field chains.
    fields: dict[str, list[tuple[str, str, Optional[str]]]] = {}
    # Each stored-row file's source and rows, for the module-copy step.
    stored_files: dict[str, tuple[str, list[IvySymbol]]] = {}
    tier_counts: dict[int, int] = {1: 0, 2: 0, 3: 0}
    total_symbols = 0
    records: list[FileRecord] = []
    build_start = time.monotonic()

    all_files = find_files_fn(root)
    for i, rel_path in enumerate(all_files):
        if i > 0 and i % 100 == 0:
            logger.info("Model build progress: %d/%d files", i, len(all_files))
        abs_path = os.path.join(root, rel_path)
        try:
            with open(abs_path, encoding="utf-8", errors="replace") as f:
                source = f.read()
        except OSError as exc:
            logger.warning("Skipping unreadable file %s: %s", rel_path, exc)
            records.append(classify_degradation(rel_path, 0, exc=exc))
            continue

        # RFC annotations (operates on comments, not declarations)
        for ann in parse_file_rfc_annotations(source, abs_path):
            model.add_node(ann)

        # The file's own include lines: a full parse's include names list every
        # module the parser pulled in, which is not what the file includes.
        file_includes[abs_path] = INCLUDE_RE.findall(source)

        # --- Extraction: precomputed or live ---
        pre = (
            precomputed_extractions.get(abs_path)
            if precomputed_extractions is not None
            else None
        )

        if pre is not None:
            # Deserialize symbols from Phase B dicts
            symbols = [IvySymbol.from_dict(d) for d in pre.symbols]
            tier_used = pre.tier_used
            # Phase B stores the tier, not why a file missed the full one.
            record = (
                None
                if tier_used == _FULL_TIER
                else _forced_tier_record(rel_path, tier_used)
                or FileRecord(
                    rel_path,
                    tier_used,
                    "parse_error",
                    f"precomputed tier {tier_used}; cause not recorded",
                )
            )

            # Extract references via cheap regex (not stored in Phase B)
            references = extract_references_regex(source, abs_path, symbols)
            _merge_variants(variants, variants_from_rows(source, symbols, tier_used))
            _merge_fields(fields, abs_path, fields_from_rows(symbols, tier_used))
            if tier_used > 0:
                stored_files[abs_path] = (source, symbols)
        else:
            # Fallback: file not in precomputed dict (or no precomputed data).
            # Lazy-init extractor on first miss to avoid silently skipping files.
            if extractor is None:
                extractor = _new_extractor()
            result = extractor.extract(source, abs_path)
            record = (
                _extraction_record(
                    rel_path,
                    result,
                    tier1_probe=tier1_probe,
                    has_resolver=include_resolver is not None,
                )
                if result.tier_used != _FULL_TIER
                else None
            )
            if result.tier_used == 0:
                records.append(record)
                continue
            symbols = result.symbols
            tier_used = result.tier_used
            references = result.references
            # The variants and the fields come from the rows, as a stored file's.
            _merge_variants(variants, variants_from_rows(source, symbols, tier_used))
            _merge_fields(fields, abs_path, fields_from_rows(symbols, tier_used))

        records.append(record or FileRecord(rel_path, _FULL_TIER, None, ""))

        if tier_used > 0:
            count = populate_model_from_symbols(
                model, symbols, abs_path, tier_used=tier_used
            )
            total_symbols += count
            tier_counts[tier_used] = tier_counts.get(tier_used, 0) + 1
            call_references.extend(references)

    emit_build_summary(
        logger,
        phase="model_build",
        builder="Model",
        records=records,
        duration_s=time.monotonic() - build_start,
        extra={
            "tiers": {str(t): tier_counts.get(t, 0) for t in (1, 2, 3)},
            "symbols": total_symbols,
        },
    )
    if file_records is not None:
        file_records.extend(records)

    # Each file's own include closure: the files Ivy merges with it, whatever
    # the File scope, built on first use. One File scope for the copy step and
    # the wiring: the closure, for a build given none.
    closures: list[Callable[[str], frozenset[str]]] = []

    def include_closure(path: str) -> frozenset[str]:
        if not closures:
            closures.append(_include_closure_scope(file_includes, include_resolver))
        return closures[0](path)

    if scope_of is None:
        scope_of = include_closure

    # A call in a module's body is each copy's, and a copy's rows sit on its
    # instance line, often in another file: one step over the stored-row files,
    # after all are read, which finds a copied module among their declarations
    # and the library files'; a continued object's plain declaration is read
    # in the copy's file's include closure. A live file's parser references
    # already hold its copies' calls.
    call_references.extend(
        extract_copy_references(stored_files, scope_of, library_files, include_closure)
    )

    # -- Wire CALLS edges --
    wire_calls(model, call_references, scope_of, variants=variants, fields=fields)

    return model


def _include_closure_scope(
    file_includes: dict[str, list[str]], include_resolver: Any | None
) -> Callable[[str], frozenset[str]]:
    """Return each file's own include closure, the File scope of a build with no tests.

    Each file's own ``include`` lines resolve through *include_resolver* from
    that file, transitively; an unresolved name is skipped, and a file the build
    did not read is a leaf. The resolver answers with real paths, so an answer
    naming a file the build read takes that file's path as the build named it.
    With no resolver a file's closure is the file alone. Resolutions and
    closures are memoized.

    Args:
        file_includes: Each read file's own include names, by its absolute path.
        include_resolver: ``(include_name, from_file) -> Optional[str]``, or
            ``None``.

    Returns:
        A file's closure from its path: normalized paths, the file's own among
        them.
    """
    includes = {
        os.path.normpath(path): (path, names) for path, names in file_includes.items()
    }
    built = {os.path.realpath(path): path for path in includes}
    as_built: dict[str, str] = {}
    resolved: dict[str, list[str]] = {}
    closures: dict[str, frozenset[str]] = {}

    def direct(path: str) -> list[str]:
        found = resolved.get(path)
        if found is None:
            found = []
            entry = includes.get(path)
            if entry is not None and include_resolver is not None:
                from_file, names = entry
                for name in names:
                    target = include_resolver(name, from_file)
                    if not target:
                        continue
                    if target not in as_built:
                        as_built[target] = built.get(
                            os.path.realpath(target), os.path.normpath(target)
                        )
                    found.append(as_built[target])
            resolved[path] = found
        return found

    def closure_of(path: str) -> frozenset[str]:
        start = os.path.normpath(path)
        closure = closures.get(start)
        if closure is None:
            seen = {start}
            stack = [start]
            while stack:
                for target in direct(stack.pop()):
                    if target not in seen:
                        seen.add(target)
                        stack.append(target)
            closure = closures[start] = frozenset(seen)
        return closure

    return closure_of


class _HeldLookup:
    """The model's declarations as a call written in one file reaches them.

    A name's holders are ``wire_calls``' (the file's own, else its File
    scope's), and so are its field and destructor rows, which make no node.
    Read by :func:`~ivy_lsp.core.semantic.method_calls.method_members`.
    """

    def __init__(
        self,
        holders: Callable[[str], list[Any]],
        variants: Mapping[str, Sequence[str]],
        fields: Callable[[str], list[tuple[str, Optional[str]]]],
    ) -> None:
        """Read a name's nodes and field rows as the file reaches them.

        Args:
            holders: A name's nodes from the file.
            variants: Each sort's variants, the build's table.
            fields: A name's field and destructor rows from the file, each its
                kind and its step sort.
        """
        self._holders = holders
        self._variants = variants
        self._fields = fields

    def declared(self, name: str) -> bool:
        """Whether a member node or field row holds *name* (``MEMBER_KINDS``)."""
        from ivy_lsp.core.semantic.method_calls import MEMBER_KINDS

        return any(node.kind in MEMBER_KINDS for node in self._holders(name)) or any(
            kind in MEMBER_KINDS for kind, _ in self._fields(name)
        )

    def state_sort(self, name: str) -> Optional[str]:
        """The sort of the individual or 0-ary function *name*, if its holders agree."""
        from ivy_lsp.core.semantic.method_calls import (
            agreed_sort,
            as_sort,
            single_return_sort,
        )

        return agreed_sort(
            (
                as_sort(node.sort_name)
                if node.kind == "individual"
                else single_return_sort(node.return_sort)
            )
            for node in self._holders(name)
            if node.kind == "individual"
            or (node.kind == "function" and node.arity == 0)
        )

    def return_sort(self, name: str) -> Optional[str]:
        """The one return sort of action or function *name*, if its holders agree."""
        from ivy_lsp.core.semantic.method_calls import agreed_sort, single_return_sort

        return agreed_sort(
            single_return_sort(node.return_sort)
            for node in self._holders(name)
            if node.kind in ("action", "function")
        )

    def variants(self, sort: str) -> Sequence[str]:
        """The variants of *sort* the build read."""
        return self._variants.get(sort, ())

    def field_sort(self, name: str) -> Optional[str]:
        """The sort a field chain steps to through *name*, if its rows agree."""
        from ivy_lsp.core.semantic.method_calls import agreed_sort

        return agreed_sort(sort for _, sort in self._fields(name))


def wire_calls(
    model: SemanticModel,
    references: Iterable[SymbolReference],
    scope_of: Callable[[str], Iterable[str]],
    *,
    variants: Optional[Mapping[str, Sequence[str]]] = None,
    fields: Optional[Mapping[str, Sequence[tuple[str, str, Optional[str]]]]] = None,
) -> int:
    """Add a ``CALLS`` edge from each call's source to each action holding its target.

    The holders of a name from a file are the model's symbol nodes whose
    qualified name is exactly that name and whose file is that file; when the
    file holds none, those whose file is in the file's File scope. A name never
    matches by its last part alone, and a type node never holds one.

    The edge goes to each holder of the target that is an action, for every
    reference, ``call`` statements included: a target whose holders are none of
    them actions (a function, an individual, a relation) gives no edge, and the
    File scope is not searched in their place.

    A method call through a value (``v.m``) is resolved when no action holds the
    target itself, as Ivy's compiler finds the member of ``v``'s sort
    (:func:`~ivy_lsp.core.semantic.method_calls.method_members`): through the
    reference's ``receiver`` for a formal or a local, whose written name is never
    looked up whole (Ivy renames its first part); else through ``v`` as a state
    variable's node, only when no member holds the target itself (a function
    ``v.m`` is the call, as Ivy finds that symbol first and navigation reads it).
    Its edges go to each member so named that an action holds, with each
    variant's own member in *variants*; a function so named gives none. A
    receiver written through fields (``p.payload.append``) steps through each
    field's row in *fields*, found from the file as a name's holders are: a
    field written in no file of the File scope is never reached. Those rows also
    make their names declared members, so a field ``S.m`` stops the search
    before ``parent(S).m``, as Ivy finds it first.

    A call made in an action's body (``source_line`` set) comes from the node of
    the action's name in the reference's file on the action's row line (for a
    call in a module's body, the copy's row on its ``instance`` line); with
    none there, from the one of that name nearest above the call. A call
    credited to the action a monitor or an ``implement`` attaches to
    (``source_line`` ``None``) comes from each holder of that action's name.
    An action calling itself gets a self-edge. Paths compare normalized.

    Args:
        model: The model the edges are added to.
        references: Call references from any of the model's files.
        scope_of: A file's File scope, from its normalized absolute path.
            Asked at most once per file.
        variants: Each sort's variants (``variant V of S``), by Ivy's name of
            the sort, as the build's files declare them; None reads none.
        fields: Each struct field's and destructor's rows, by Ivy's qualified
            name, each as its file, its kind (``field``, ``destructor``) and the
            sort a field chain steps to through it, None for no step
            (``fields_from_rows``); None reads none.

    Returns:
        The number of edges added.
    """
    from ivy_lsp.core.semantic.edges import SemanticEdgeType
    from ivy_lsp.core.semantic.method_calls import method_members
    from ivy_lsp.core.semantic.nodes import SymbolNode

    by_name: dict[str, list[tuple[str, Any]]] = defaultdict(list)
    for node in model.get_nodes_by_type(SymbolNode):
        by_name[node.qualified_name].append((os.path.normpath(node.file), node))
    scopes: dict[str, frozenset[str]] = {}
    # Files whose scope_of answer is one frozenset share its normalized copy.
    normalized: dict[frozenset[str], frozenset[str]] = {}
    holders_of: dict[tuple[str, str], list[Any]] = {}

    def normalize(scope: Iterable[str]) -> frozenset[str]:
        if not isinstance(scope, frozenset):
            return frozenset(os.path.normpath(p) for p in scope)
        found = normalized.get(scope)
        if found is None:
            found = normalized[scope] = frozenset(os.path.normpath(p) for p in scope)
        return found

    def in_reach(named: Sequence[tuple[str, Any]], file: str) -> list[Any]:
        # The file's own entries of a name, else those in its File scope.
        found = [item for path, item in named if path == file]
        if not found and named:
            scope = scopes.get(file)
            if scope is None:
                scope = scopes[file] = normalize(scope_of(file))
            found = [item for path, item in named if path in scope]
        return found

    def holders(name: str, file: str) -> list[Any]:
        found = holders_of.get((name, file))
        if found is None:
            found = holders_of[(name, file)] = in_reach(by_name.get(name, []), file)
        return found

    # Each field's and destructor's rows, by name: (file, (kind, step sort)).
    field_rows: dict[str, list[tuple[str, tuple[str, Optional[str]]]]] = {
        name: [(os.path.normpath(path), (kind, sort)) for path, kind, sort in rows]
        for name, rows in (fields or {}).items()
    }
    fields_of: dict[tuple[str, str], list[tuple[str, Optional[str]]]] = {}

    def field_holders(name: str, file: str) -> list[tuple[str, Optional[str]]]:
        found = fields_of.get((name, file))
        if found is None:
            found = fields_of[(name, file)] = in_reach(field_rows.get(name, []), file)
        return found

    actions_of: dict[tuple[str, str], list[Any]] = {}

    def actions(name: str, file: str) -> list[Any]:
        found = actions_of.get((name, file))
        if found is None:
            found = actions_of[(name, file)] = [
                node for node in holders(name, file) if node.kind == "action"
            ]
        return found

    def sources(ref: SymbolReference, file: str) -> list[Any]:
        if ref.source_line is None:
            return holders(ref.source_name, file)
        own = [node for path, node in by_name.get(ref.source_name, []) if path == file]
        # A node's line is 1-based; a reference's lines are 0-based.
        on_row = [node for node in own if node.line == ref.source_line + 1]
        if on_row:
            return on_row
        above = [node for node in own if node.line <= ref.line + 1]
        if not above:
            return []
        nearest = max(above, key=lambda node: node.line)
        logger.debug(
            "Call at %s:%d: no %s node on row line %d; %d is the nearest above",
            file,
            ref.line + 1,
            ref.source_name,
            ref.source_line + 1,
            nearest.line,
        )
        return [nearest]

    table: Mapping[str, Sequence[str]] = variants or {}
    lookups: dict[str, _HeldLookup] = {}

    def members(ref: SymbolReference, file: str) -> list[Any]:
        lookup = lookups.get(file)
        if lookup is None:
            lookup = lookups[file] = _HeldLookup(
                lambda name: holders(name, file),
                table,
                lambda name: field_holders(name, file),
            )
        if ref.receiver is None and lookup.declared(ref.target_name):
            # Ivy finds the symbol ``v.m`` itself before a method call through
            # ``v`` (``find_polymorphic_symbol``), whatever member kind holds it.
            return []
        return [
            node
            for name in method_members(ref.target_name, ref.receiver, lookup)
            for node in actions(name, file)
        ]

    before = model.edge_count()
    for ref in references:
        if not ref.file_path:
            continue
        file = os.path.normpath(ref.file_path)
        targets = [] if ref.receiver is not None else actions(ref.target_name, file)
        if not targets:
            targets = members(ref, file)
        if not targets:
            continue
        for source in sources(ref, file):
            for target in targets:
                model.add_edge(source.id, SemanticEdgeType.CALLS, target.id)
    return model.edge_count() - before
