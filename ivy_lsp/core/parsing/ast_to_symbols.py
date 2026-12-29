"""Convert Ivy AST declarations to IvySymbol trees.

Walks the flat declaration list produced by ``ivy_parser.parse()`` and
emits a list of :class:`IvySymbol` instances.  Dot-prefixed names
(produced by the parser for nested ``object`` bodies) are reassembled
into a parent/child hierarchy via :func:`_reconstruct_hierarchy`.
"""

from __future__ import annotations

import functools
import os
import re
from bisect import bisect_right
from dataclasses import replace
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Set,
    Tuple,
)

from lsprotocol.types import SymbolKind

from ivy_lsp.core.parsing.fallback_scanner import _read_dotted_name
from ivy_lsp.core.parsing.object_scopes import DeclarationScopes
from ivy_lsp.core.parsing.symbols import IvySymbol, SymbolReference
from ivy_lsp.core.parsing.token_stream import reserved_words, tokenize_ivy
from ivy_lsp.core.patterns import IVY_NUMBERED_LABEL_RE, MIXER_NAME_RE
from ivy_lsp.infra.observability import get_logger
from ivy_lsp.infra.utils.name_utils import get_last_component
from ivy_lsp.infra.utils.position_utils import ivy_location_to_range

if TYPE_CHECKING:
    # Imported where it is used, so this module loads no more modules than it did.
    from ivy_lsp.core.semantic.method_calls import Receiver

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def ast_to_symbols(ivy_obj: Any, filename: str, source: str) -> List[IvySymbol]:
    """Convert a parsed Ivy AST into a hierarchical list of symbols.

    Args:
        ivy_obj: The result of ``ivy_parser.parse()`` (has ``.decls``).
        filename: The originating file path.
        source: The full source text (needed for line-length lookups, and
            lexed once for the lines of its ``action``/``method`` keywords).

    An action's row, a module's, a monitor's and the action Ivy makes of a
    monitor's body keep the names of every object around them, which Ivy's
    parser leaves off inside a ``...`` continuation (:class:`DeclarationScopes`).

    A module copy's rows (``instance tdata : arr(pos,byte)``) sit on the
    copy's ``instance`` line, where Ivy places them, whether the module is the
    file's own or an included file's (:func:`_place_at_instantiation`). A
    copy's declarations that Ivy locates at the ``instance`` line keep Ivy's
    names: that line is the copy's, not a declaration's own, so no object
    around it is put back, as :meth:`DeclarationScopes.qualified_declaration`
    keeps a copy's name. The action Ivy makes of a copy's monitor body has no
    location of its own and is read as any monitor body is.

    Returns:
        A list of top-level ``IvySymbol`` instances with nested children.
    """
    if ivy_obj is None or not hasattr(ivy_obj, "decls"):
        return []

    flat_symbols: List[IvySymbol] = []
    abs_filename = os.path.abspath(filename) if filename else filename
    real_path = _memoised_realpath()
    real_filename = real_path(filename) if filename else filename
    declaration_lines = _ActionDeclarationLines(source, filename)
    declaration_scopes = DeclarationScopes(source, filename)
    monitors = _monitors_by_body_name(ivy_obj.decls)
    variants = _variant_bases(ivy_obj.decls)
    module_attributes = _module_attribute_places(ivy_obj.decls)
    for decl in ivy_obj.decls:
        try:
            if is_from_included_file(decl, abs_filename):
                continue
            syms = _convert_decl(
                decl, filename, source, declaration_lines, monitors, variants
            )
            _anchor_unlocated_symbols(syms, decl, abs_filename, source)
            _mark_expansions(syms, decl, module_attributes)
            if _place_at_instantiation(syms, decl, real_filename, source, real_path):
                flat_symbols.extend(syms)
                continue
            flat_symbols.extend(
                _with_enclosing_objects(sym, declaration_scopes) for sym in syms
            )
        except Exception:
            logger.warning(
                "Failed to convert declaration %s in %s; symbol will be "
                "missing from outline",
                type(decl).__name__,
                filename,
                exc_info=True,
            )

    return _reconstruct_hierarchy(flat_symbols)


def library_declarations(
    ivy_obj: Any,
    filename: str,
    library_dir: Optional[str],
    read_source: Callable[[str], Optional[str]],
) -> Dict[str, List[IvySymbol]]:
    """Return the standard library's declarations a parse of *filename* placed.

    :func:`ast_to_symbols` keeps the declarations *filename* owns and drops the
    rest. Of those it drops, a declaration whose own file is in *library_dir*
    is a library declaration: one written in a library file, or placed there
    when a protocol type instantiates a library module (``vector[t]``). Each is
    converted as :func:`ast_to_symbols` converts a file's own, against its
    library file, so its line is the one Ivy's parse gives.

    Args:
        ivy_obj: The result of ``ivy_parser.parse()`` (has ``.decls``).
        filename: The file that was parsed.
        library_dir: The standard library's directory; None stores nothing.
        read_source: Returns a library file's text by its real path, or None
            when it cannot be read.

    Returns:
        The library files' real paths, each with its top-level symbols.
    """
    if ivy_obj is None or not hasattr(ivy_obj, "decls") or not library_dir:
        return {}
    library_real = os.path.realpath(library_dir)
    abs_filename = os.path.abspath(filename) if filename else filename
    # Over every declaration: a monitor's body and its MixinDecl can fall in
    # different groups, since the body has no location of its own.
    monitors = _monitors_by_body_name(ivy_obj.decls)
    # Read as :func:`ast_to_symbols` reads it, so a library variant's type row
    # stores the keyword a protocol variant's does.
    variants = _variant_bases(ivy_obj.decls)
    module_attributes = _module_attribute_places(ivy_obj.decls)
    groups: Dict[str, List[Any]] = {}
    for decl in ivy_obj.decls:
        try:
            if not is_from_included_file(decl, abs_filename):
                continue
            owner = _library_owner(decl, library_real)
            if owner is None or is_from_included_file(decl, owner):
                continue
            groups.setdefault(owner, []).append(decl)
        except Exception:
            logger.debug(
                "Cannot place declaration %s of %s",
                type(decl).__name__,
                filename,
                exc_info=True,
            )

    placed: Dict[str, List[IvySymbol]] = {}
    real_path = _memoised_realpath()
    for owner, decls in groups.items():
        source = read_source(owner)
        if source is None:
            continue
        declaration_lines = _ActionDeclarationLines(source, owner)
        flat: List[IvySymbol] = []
        for decl in decls:
            try:
                syms = _convert_decl(
                    decl, owner, source, declaration_lines, monitors, variants
                )
                _anchor_unlocated_symbols(syms, decl, owner, source)
                _mark_expansions(syms, decl, module_attributes)
                _place_at_instantiation(syms, decl, owner, source, real_path)
                flat.extend(syms)
            except Exception:
                logger.warning(
                    "Failed to convert library declaration %s in %s",
                    type(decl).__name__,
                    owner,
                    exc_info=True,
                )
        placed[owner] = _reconstruct_hierarchy(flat)
    return placed


def _place_at_instantiation(
    syms: List[IvySymbol],
    decl: Any,
    owner: str,
    source: str,
    real_path: Callable[[str], str],
) -> bool:
    """Put a declaration Ivy placed by instantiating a module on that line.

    Ivy gives such a declaration the instantiating statement's location, with
    a ``reference`` to the module body (``instance tdata : arr(pos,byte)`` in
    a protocol file, ``vector[t].append`` at ``collections.ivy:160``,
    ``instantiate array(domain,range)``). The converters may read another line
    for it (an action with no ``defines()`` location falls to the first
    ``action append`` in the file's text: the module body's, or any earlier
    declaration of that name), so the statement's line
    (:func:`_instantiation_range`) is set on its symbols. Both the parser
    path's rows of a file (:func:`ast_to_symbols`) and the library's
    (:func:`library_declarations`) are placed so. A declaration written in the
    file carries no reference and keeps its line.

    Args:
        syms: The symbols converted from *decl*.
        decl: One of Ivy's declarations.
        owner: The real path of the file being converted.
        source: That file's text.
        real_path: ``os.path.realpath``, memoised for the pass
            (:func:`_memoised_realpath`).

    Returns:
        Whether *syms* were placed: :func:`ast_to_symbols` keeps such rows'
        names as Ivy gives them.
    """
    placed = _instantiation_range(decl, owner, source, real_path)
    if placed is None:
        return False
    for sym in syms:
        sym.range = placed
    return True


def _mark_expansions(
    syms: List[IvySymbol], decl: Any, module_attributes: Set[Tuple[str, int]]
) -> None:
    """Mark the rows of a declaration that Ivy copied from a module.

    Every location in a copy holds a ``reference`` to the module's body, so the first
    one tells: the declaration's own, or that of a part of it for a kind Ivy gives none
    (a relation, a type, an object, a definition). A copied attribute's holds none: it
    is the place of the module's attribute.

    A name with brackets is left unmarked: a member of ``vector[t]``, which an
    ``autoinstance`` and no ``instance`` or ``instantiate`` statement asks for, and the
    action made of a monitor's body (``set[after2]``).

    Args:
        syms: The symbols converted from *decl*.
        decl: One of Ivy's declarations.
        module_attributes: Where the modules' own attributes stand
            (:func:`_module_attribute_places`).
    """
    first = getattr(decl, "lineno", None)
    if first is None:
        first, _ = next(_located_descendants(decl, ""), (None, False))
    copied = getattr(first, "reference", None) is not None
    if not copied and _attribute_place(decl) not in module_attributes:
        return
    for sym in syms:
        sym.expansion = "[" not in sym.name


def _attribute_place(decl: Any) -> Optional[Tuple[str, int]]:
    """Return the file and line of an ``attribute`` statement; None for another."""
    import ivy.ivy_ast as ia

    if not isinstance(decl, ia.AttributeDecl) or not decl.args:
        return None
    lineno = getattr(decl.args[0], "lineno", None)
    return None if lineno is None else (lineno.filename, lineno.line)


def _module_attribute_places(decls: Any) -> Set[Tuple[str, int]]:
    """Return the file and line of each ``attribute`` a module's body holds.

    A module inside a module needs no look: a copy of what a copied module holds has
    a ``reference``.
    """
    import ivy.ivy_ast as ia

    modules = (d.args[0] for d in decls if isinstance(d, ia.ModuleDecl) and d.args)
    places = (_attribute_place(decl) for m in modules for decl in m.args[1].decls)
    return {place for place in places if place is not None}


def _memoised_realpath() -> Callable[[str], str]:
    """Return ``os.path.realpath`` answering each name once, for one pass.

    Ivy's locations in one parse name a handful of files, while every
    declaration of a module copy asks for its location's real path. The memo
    lives as long as the pass that made it, so a link changed later is read
    afresh.
    """
    known: Dict[str, str] = {}

    def real_path(name: str) -> str:
        found = known.get(name)
        if found is None:
            found = known[name] = os.path.realpath(name)
        return found

    return real_path


def _instantiation_range(
    decl: Any, owner: str, source: str, real_path: Callable[[str], str]
) -> Optional[Tuple[int, int, int, int]]:
    """Return the range of the line that instantiates *decl* in *owner*, or None.

    The one placement rule of a module copy's declaration: its rows
    (:func:`_place_at_instantiation`) and the ``source_line`` of a call in its
    body (:func:`_extract_refs_from_decl`) both read it. A nested copy (a
    module that instantiates a module) carries the outermost instantiating
    line of *owner*, as Ivy gives it.

    Args:
        decl: One of Ivy's declarations.
        owner: The real path of the file being converted.
        source: That file's text.
        real_path: ``os.path.realpath``, memoised for the pass
            (:func:`_memoised_realpath`).

    Returns:
        The 0-based range of the whole line Ivy's location names, when that
        location carries a ``reference`` to a module's body and names *owner*;
        None for a declaration written where it stands, for a location in
        another file, or for one that names no line.
    """
    lineno = getattr(decl, "lineno", None)
    if lineno is None or getattr(lineno, "reference", None) is None:
        return None
    name = getattr(lineno, "filename", None)
    if not name or real_path(name) != owner:
        return None
    rng = ivy_location_to_range(lineno, source)
    placed = (rng.start.line, rng.start.character, rng.end.line, rng.end.character)
    return None if placed == _NO_RANGE else placed


def _library_owner(decl: Any, library_real: str) -> Optional[str]:
    """Return the library file a declaration belongs to, by real path, or None.

    Its own location decides (:func:`_own_location_file`). A declaration Ivy
    gives no location of its own belongs to a library file only when every
    located descendant lies in the library, as an expansion of ``vector[t]``
    does; one with a descendant in a protocol file is that file's (a protocol's
    own ``instance``), and the file's own parse keeps it.
    """
    own = _own_location_file(decl)
    if own is not None:
        real = os.path.realpath(own)
        return real if real.startswith(library_real + os.sep) else None
    counts: Dict[str, int] = {}
    stack = list(getattr(decl, "args", ()) or ())
    seen: set[int] = set()
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        stack.extend(getattr(node, "args", ()) or ())
        lineno = getattr(node, "lineno", None)
        name = getattr(lineno, "filename", None) if lineno is not None else None
        if not name:
            continue
        real = os.path.realpath(name)
        if not real.startswith(library_real + os.sep):
            return None
        counts[real] = counts.get(real, 0) + 1
    if not counts:
        return None
    return max(sorted(counts.items()), key=lambda item: item[1])[0]


_NO_RANGE = (0, 0, 0, 0)


def _is_generated_name(name: str) -> bool:
    """Return whether Ivy's parser invented *name* rather than reading it.

    Ivy's parser names a declaration its source leaves unnamed from a counter:
    the whole last dot-separated part is a counter prefix and digits
    (``prop27``, ``vector[t].impl.native104``), or the name ends with a bracketed
    kind and digits (``append[after133]``). The test reads
    ``IVY_NUMBERED_LABEL_RE`` from the end of the name, since a written name can
    hold brackets with dots inside (``vector[tls.cipher_suite].domain.next``).

    Args:
        name: A row's name, as Ivy's parse gave it.

    Returns:
        True when the pattern's last match ends the name and, for a counter
        prefix, starts the name or follows a ``.``.
    """
    last = None
    for last in IVY_NUMBERED_LABEL_RE.finditer(name):
        pass
    if last is None or last.end() != len(name):
        return False
    if last.group(2) is None:
        return True
    return last.start() == 0 or name[last.start() - 1] == "."


def _anchor_unlocated_symbols(
    syms: List[IvySymbol], decl: Any, abs_filename: Optional[str], source: str
) -> None:
    """Give symbols that fell to the zero range the line their body names.

    An ``instance`` expansion carries no location of its own and its
    synthetic names (``i.a[afterN]``) never match the keyword scan, but its
    statements are located at the instantiation site in this file. That is
    where a reader would look for it.
    """
    if not any(s.range == _NO_RANGE for s in syms):
        return
    loc = _first_local_location(decl, abs_filename)
    if loc is None:
        return
    rng = ivy_location_to_range(loc, source)
    anchored = (rng.start.line, rng.start.character, rng.end.line, rng.end.character)
    if anchored == _NO_RANGE:
        return
    for sym in syms:
        if sym.range == _NO_RANGE:
            sym.range = anchored


def _first_local_location(decl: Any, abs_filename: Optional[str]) -> Any:
    """Return the first descendant location that names *abs_filename*, else None."""
    if abs_filename is None:
        return None
    for lineno, is_local in _located_descendants(decl, abs_filename):
        if is_local:
            return lineno
    return None


def _located_descendants(decl: Any, abs_filename: str) -> Iterator[Tuple[Any, bool]]:
    """Yield ``(lineno, is_local)`` for every located descendant of *decl*.

    Pre-order, source order, each node once; a location whose filename cannot
    be normalised is skipped rather than guessed at.
    """
    seen: set[int] = set()
    stack = list(reversed(getattr(decl, "args", ()) or ()))
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        stack.extend(reversed(getattr(node, "args", ()) or ()))
        lineno = getattr(node, "lineno", None)
        node_filename = (
            getattr(lineno, "filename", None) if lineno is not None else None
        )
        if not node_filename:
            continue
        try:
            yield lineno, os.path.abspath(node_filename) == abs_filename
        except (TypeError, ValueError):
            continue


# ---------------------------------------------------------------------------
# Hierarchy reconstruction
# ---------------------------------------------------------------------------


def _with_enclosing_objects(sym: IvySymbol, scopes: DeclarationScopes) -> IvySymbol:
    """Give an action-kind or a module's row the objects' names its parse left off.

    A row whose outer object has no row in the file stays at the top level with
    its dotted name, as any such row does.
    """
    named = sym.kind == SymbolKind.Method or sym.decl_keyword == "module"
    if not named or not sym.range:
        return sym
    name = scopes.qualified(sym.name, sym.range[0] + 1)
    return sym if name == sym.name else replace(sym, name=name)


def _reconstruct_hierarchy(flat_symbols: List[IvySymbol]) -> List[IvySymbol]:
    """Nest dot-prefixed symbols under their parent.

    Given flat symbols ``["frame", "frame.ack", "frame.ack.largest_acked"]``,
    produces ``"frame"`` with child ``"ack"`` with child ``"largest_acked"``.

    When multiple symbols share the same name (e.g. an ObjectDecl and a
    TypeDecl both named ``"bit"``), the Module/Namespace symbol is
    preferred as the parent target.  The TypeDecl for inner ``type this``
    is itself nested as a child.
    """
    root_symbols: List[IvySymbol] = []
    # Maps full dotted name to the *preferred parent* symbol.
    # Module/Namespace kinds win over others because children should
    # nest under the object/module, not the inner ``type this``.
    by_name: Dict[str, IvySymbol] = {}

    _CONTAINER_KINDS = {SymbolKind.Module, SymbolKind.Namespace}
    # Attribute (Constant) and native (String) symbols use callatom-composed
    # dotted names that are qualified references, not parser-flattened scopes.
    # They must stay flat at root level even when their name contains dots.
    _FLAT_KINDS = {SymbolKind.Constant, SymbolKind.String}

    # First pass: index symbols, preferring container kinds.
    for sym in flat_symbols:
        existing = by_name.get(sym.name)
        if existing is None:
            by_name[sym.name] = sym
        elif sym.kind in _CONTAINER_KINDS and existing.kind not in _CONTAINER_KINDS:
            # New sym is a container, existing is not — replace.
            by_name[sym.name] = sym
        # Otherwise keep the existing entry (first container wins, or
        # first non-container if no container is seen).

    # Second pass: nest children and collect roots.
    for sym in flat_symbols:
        if sym.kind in _FLAT_KINDS:
            root_symbols.append(sym)
            continue
        if "." in sym.name:
            # Check whether a container symbol with the *same* full
            # dotted name already exists.  If so, this is the inner
            # ``type this`` that should be nested *inside* the existing
            # container child, not added as a sibling under the parent.
            existing_child = by_name.get(sym.name)
            if (
                existing_child is not None
                and existing_child is not sym
                and existing_child.kind in _CONTAINER_KINDS
            ):
                # A nested row keeps every field but its name.
                child = replace(sym, name=sym.name.rsplit(".", 1)[1])
                existing_child.children.append(child)
                continue

            parent_name = sym.name.rsplit(".", 1)[0]
            if parent_name in by_name:
                child = replace(sym, name=sym.name.rsplit(".", 1)[1])
                by_name[parent_name].children.append(child)
                # Register the child under its full name so deeper
                # nesting can find it (e.g. "frame.ack" is parent of
                # "frame.ack.largest_acked").  Only register if no
                # container already owns this name slot.
                if by_name.get(sym.name) is sym:
                    by_name[sym.name] = child
                continue

        # Non-dotted name: check if this is the canonical entry or a
        # duplicate that should be nested as a child of the container.
        if sym.name in by_name and by_name[sym.name] is not sym:
            # This is the *non-preferred* duplicate (e.g., TypeDecl
            # ``"bit"`` when an ObjectDecl ``"bit"`` is the container).
            parent = by_name[sym.name]
            if parent.kind in _CONTAINER_KINDS:
                parent.children.append(replace(sym))
                continue

        root_symbols.append(sym)

    return root_symbols


# ---------------------------------------------------------------------------
# Per-declaration converters
# ---------------------------------------------------------------------------


def _convert_decl(
    decl: Any,
    filename: str,
    source: str,
    declaration_lines: Optional[_ActionDeclarationLines] = None,
    monitors: Optional[Dict[str, Tuple[Any, str]]] = None,
    variants: Optional[Dict[str, str]] = None,
) -> List[IvySymbol]:
    """Dispatch a single declaration to the appropriate handler.

    *monitors* is :func:`_monitors_by_body_name` of the declaration list *decl*
    belongs to; without it a monitor's body stores the kind its name carries.
    *variants* is :func:`_variant_bases` of that list; without it a variant's
    type row stores ``type``.

    Returns a (possibly empty) list of flat ``IvySymbol`` instances.
    """
    import ivy.ivy_ast as ia

    if isinstance(decl, ia.ObjectDecl):
        return _convert_object(decl, filename, source)
    if isinstance(decl, ia.ActionDecl):
        return _convert_action(decl, filename, source, declaration_lines, monitors)
    if isinstance(decl, ia.TypeDecl):
        return _convert_type(decl, filename, source, variants)
    if isinstance(decl, ia.DefinitionDecl):
        return _convert_definition(decl, filename, source)
    if isinstance(decl, ia.PropertyDecl):
        return _convert_labeled(
            decl, filename, source, SymbolKind.Property, keyword="property"
        )
    if isinstance(decl, ia.AxiomDecl):
        return _convert_labeled(
            decl, filename, source, SymbolKind.Property, keyword="axiom"
        )
    if isinstance(decl, ia.ConjectureDecl):
        return _convert_labeled(
            decl,
            filename,
            source,
            SymbolKind.Property,
            keyword="conjecture",
            written_as=_CONJECTURE_DECL_KEYWORDS,
        )
    if isinstance(decl, ia.IsolateDecl):
        return _convert_isolate(decl, filename, source)
    if isinstance(decl, ia.ModuleDecl):
        return _convert_module(decl, filename, source)
    if isinstance(decl, ia.AliasDecl):
        return _convert_alias(decl, filename, source)
    if isinstance(decl, ia.DerivedDecl):
        return _convert_derived(decl, filename, source)
    if isinstance(decl, ia.InterpretDecl):
        return _convert_interpret(decl, filename, source)
    if isinstance(decl, ia.SchemaDecl):
        return _convert_schema(decl, filename, source)
    if isinstance(decl, ia.TheoremDecl):
        return _convert_theorem(decl, filename, source)
    # ConstantDecl check must come after subclass checks (DestructorDecl,
    # ConstructorDecl inherit from ConstantDecl).
    if isinstance(decl, ia.DestructorDecl):
        return _convert_constant(
            decl,
            filename,
            source,
            SymbolKind.Field,
            keyword="destructor",
            records_sort=True,
        )
    if isinstance(decl, ia.ConstructorDecl):
        return _convert_constant(
            decl, filename, source, SymbolKind.EnumMember, keyword="constructor"
        )
    if isinstance(decl, ia.ConstantDecl):
        return _convert_constant_or_relation(decl, filename, source)
    if isinstance(decl, ia.InstantiateDecl):
        return _convert_instantiate(decl, filename, source)
    if isinstance(decl, ia.VariantDecl):
        # The variant's row is the one the TypeDecl before it gives its type,
        # which reads its keyword and base from *variants*: this adds no row.
        return []
    if isinstance(decl, ia.MixinDecl):
        return _convert_mixin(decl, filename, source)
    if isinstance(decl, ia.ExportDecl):
        return _convert_export(decl, filename, source)
    if isinstance(decl, ia.ImportDecl):
        return _convert_import(decl, filename, source)
    if isinstance(decl, ia.NativeDecl):
        return _convert_native(decl, filename, source)
    if isinstance(decl, ia.AttributeDecl):
        return _convert_attribute(decl, filename, source)

    logger.debug("No converter for %s", type(decl).__name__)
    return []


# ---------------------------------------------------------------------------
# Type declarations
# ---------------------------------------------------------------------------


def _convert_type(
    decl: Any,
    filename: str,
    source: str,
    variants: Optional[Dict[str, str]] = None,
) -> List[IvySymbol]:
    """Convert a TypeDecl to its type's row (SymbolKind.Class) and its fields' rows.

    For enum types (``type sk = {a, b}``), the type's detail lists the enum's
    members. The type a ``variant V of B`` declares (a name of *variants*) stores
    keyword ``variant`` and detail ``of B``. A struct's fields follow the type's
    row, one row each (:func:`_struct_field_rows`).

    Args:
        decl: The TypeDecl.
        filename: The originating file path.
        source: The file's text.
        variants: :func:`_variant_bases` of the parse's declarations.

    Returns:
        The type's row, then its fields' rows; none when it defines no name.
    """
    defs = decl.defines()
    if not defs:
        return []

    name = defs[0][0]
    loc = defs[0][1] if len(defs[0]) >= 2 else None
    base = variants.get(name) if variants else None
    keyword = "type" if base is None else "variant"
    rng = _loc_to_tuple(loc, source, name=name, keyword=keyword)
    detail = _extract_enum_detail(decl) if base is None else f"of {base}"

    return [
        IvySymbol(
            name=name,
            kind=SymbolKind.Class,
            range=rng,
            detail=detail,
            file_path=filename,
            decl_keyword=keyword,
        ),
        *_struct_field_rows(decl, filename, source),
    ]


def _struct_field_rows(decl: Any, filename: str, source: str) -> List[IvySymbol]:
    """Return a row for each field of a TypeDecl whose sort is a struct.

    Ivy's parse makes no declaration of a struct's field: each is an atom of the
    TypeDef's ``StructSort``, named as Ivy names the field (``o.f`` for a field
    of ``type this`` in ``object o``; ``f``, beside the type, for a top-level
    ``type r = struct {f : t}``), with its sort and its own line (a module copy's
    on its ``instance`` line). A field's line holds no keyword, so its row stores
    ``field``; its detail is its sort (``: t``).

    Args:
        decl: The TypeDecl.
        filename: The originating file path.
        source: The file's text.

    Returns:
        The fields' rows in the order they are written; none for another sort.
    """
    import ivy.ivy_ast as ia

    try:
        type_def = decl.args[0]
        sort = type_def.args[1] if len(type_def.args) >= 2 else None
    except (IndexError, AttributeError):
        logger.debug("Could not read the sort of %s", type(decl).__name__)
        return []
    if not isinstance(sort, ia.StructSort):
        return []
    return [
        IvySymbol(
            name=atom.rep,
            kind=SymbolKind.Field,
            range=_loc_to_tuple(getattr(atom, "lineno", None), source),
            detail=_extract_constant_detail(atom),
            file_path=filename,
            decl_keyword="field",
        )
        for atom in sort.args
    ]


def _variant_bases(decls: Any) -> Dict[str, str]:
    """Map each variant one parse declares to its base sort, by Ivy's names.

    The parser emits ``variant V of B = struct {…}`` as a TypeDecl, which gives
    ``V`` its row, followed by a VariantDecl with no location of its own whose
    ``VariantDef`` names the variant first and the base second, as Ivy's compiler
    reads it (``ivy_compiler.py:1249-1254``). Only the name ties the two, so
    :func:`_convert_type` reads this map. A module copy's variant is read as any
    other (``mc.inner`` of ``mc : m(t)``).

    Args:
        decls: The declaration list of one parse.

    Returns:
        ``{variant name: base sort name}``.
    """
    import ivy.ivy_ast as ia

    bases: Dict[str, str] = {}
    for decl in decls:
        if not isinstance(decl, ia.VariantDecl):
            continue
        for definition in decl.args:
            try:
                variant, base = definition.args[0].rep, definition.args[1].rep
            except (IndexError, AttributeError):
                logger.debug("Could not read the variant and base of a VariantDecl")
                continue
            if isinstance(variant, str) and isinstance(base, str):
                bases[variant] = base
    return bases


def _extract_enum_detail(decl: Any) -> Optional[str]:
    """If the TypeDecl defines an enumerated sort, return 'enum: a, b, ...'."""
    import ivy.ivy_ast as ia

    try:
        type_def = decl.args[0]  # TypeDef
        if len(type_def.args) >= 2:
            sort_part = type_def.args[1]
            if isinstance(sort_part, ia.EnumeratedSort):
                variant_names = [getattr(a, "relname", str(a)) for a in sort_part.args]
                return "enum: " + ", ".join(variant_names)
    except (IndexError, AttributeError):
        logger.debug("Could not extract enum detail from %s", type(decl).__name__)
    return None


# ---------------------------------------------------------------------------
# Object declarations
# ---------------------------------------------------------------------------


def _convert_object(decl: Any, filename: str, source: str) -> List[IvySymbol]:
    """Convert an ObjectDecl to SymbolKind.Module.

    The parser builds an ObjectDecl for an ``object``, for an ``isolate``
    written with a body and for an ``instance`` of a module it can see, so the
    keyword is read on the declaration's line, and ``object`` stands in when
    that line cannot answer (a member expanded from an instance).
    """
    defs = decl.defines()
    if not defs:
        # Fallback: try args[0].relname
        name = _name_from_args(decl)
        if name is None:
            return []
        return [
            IvySymbol(
                name=name,
                kind=SymbolKind.Module,
                range=(0, 0, 0, 0),
                file_path=filename,
                decl_keyword="object",
            )
        ]

    name = defs[0][0]
    loc = defs[0][1] if len(defs[0]) >= 2 else None
    rng = _loc_to_tuple(loc, source, name=name, keyword="object")
    written = _keyword_as_written(
        source, loc, filename, name, tuple(_OBJECT_DECL_KEYWORDS)
    )

    return [
        IvySymbol(
            name=name,
            kind=SymbolKind.Module,
            range=rng,
            file_path=filename,
            decl_keyword=_OBJECT_DECL_KEYWORDS[written] if written else "object",
        )
    ]


# ---------------------------------------------------------------------------
# Action declarations
# ---------------------------------------------------------------------------


_DECLARING_KEYWORDS = frozenset({"ACTION", "METHOD"})

# Written right before ``action``, these declare the action that follows.
_ACTION_QUALIFIERS = frozenset({"EXPORT", "IMPORT"})


class _ActionDeclarationLines:
    """The lines of a file's ``action``/``method`` keywords, by the leaf each declares.

    Read from one ``tokenize_ivy`` pass, made at the first lookup, so a file
    with no action to place costs no lexer pass. A lexer error ends the token
    stream early, and a declaration past it finds no keyword.
    """

    def __init__(self, source: str, filename: str) -> None:
        self._source = source
        self._filename = filename
        self._by_leaf: Optional[Dict[str, List[int]]] = None
        # ``export action`` or ``import action`` by (leaf, line); any other
        # declaration is written ``action`` (``method`` is no stored word).
        self._qualified: Dict[Tuple[str, int], str] = {}

    def nearest_at_or_above(self, leaf_name: str, line: int) -> Optional[int]:
        """Return the 1-based line of the nearest keyword declaring *leaf_name*.

        Args:
            leaf_name: The action's name after its last dot.
            line: A 1-based line inside the declaration.

        Returns:
            The line of the last such keyword at or above *line*, or None.
        """
        if self._by_leaf is None:
            self._by_leaf = self._read()
        lines = self._by_leaf.get(leaf_name, [])
        i = bisect_right(lines, line)
        return lines[i - 1] if i else None

    def keyword_at(self, leaf_name: str, line: int) -> str:
        """Return the keyword of the declaration of *leaf_name* on *line*.

        Args:
            leaf_name: The action's name after its last dot.
            line: The 1-based line :meth:`nearest_at_or_above` gave.

        Returns:
            ``export action`` or ``import action`` when ``export`` or ``import``
            comes right before that ``action``, else ``action``.
        """
        if self._by_leaf is None:
            self._by_leaf = self._read()
        return self._qualified.get((leaf_name, line), "action")

    def _read(self) -> Dict[str, List[int]]:
        tokens = tokenize_ivy(self._source, self._filename).tokens
        by_leaf: Dict[str, List[int]] = {}
        for i, tok in enumerate(tokens):
            if tok.type not in _DECLARING_KEYWORDS:
                continue
            name, _ = _read_dotted_name(tokens, i + 1)
            if name is None:
                continue
            leaf = get_last_component(name)
            by_leaf.setdefault(leaf, []).append(tok.lineno)
            if (
                tok.type == "ACTION"
                and i > 0
                and tokens[i - 1].type in _ACTION_QUALIFIERS
            ):
                self._qualified[(leaf, tok.lineno)] = (
                    f"{tokens[i - 1].type.lower()} action"
                )
        return by_leaf


def _convert_action(
    decl: Any,
    filename: str,
    source: str,
    declaration_lines: Optional[_ActionDeclarationLines] = None,
    monitors: Optional[Dict[str, Tuple[Any, str]]] = None,
) -> List[IvySymbol]:
    """Convert an ActionDecl to SymbolKind.Method with param/return detail.

    Actions are stateful procedures that can modify state, unlike pure
    functions/relations.  We use Method to distinguish them in the LSP
    symbol outline.

    The row sits on the action's declaration line: Ivy's parser gives a
    declaration its body's line whenever the body has one, and gives an object
    member none, so the line is read from the lexer's tokens instead
    (:func:`_declaration_line`). The keyword is the one written there:
    ``action``, ``export action`` or ``import action``.

    The parser also generates an ActionDecl for each monitor's body, named
    ``<target>[<kind>N]``. Such a row is synthetic and stores its monitor's
    keyword (:func:`_monitor_keyword`), never ``action``; without *monitors*
    it stores the kind its name carries.
    """
    defs = decl.defines()
    if not defs:
        return []

    name = defs[0][0]
    loc = defs[0][1] if len(defs[0]) >= 2 else None
    # Use the leaf name (after last dot) for source scanning, since nested
    # actions have dotted names like "quic_packet_type.next".
    leaf_name = get_last_component(name)
    if declaration_lines is None:
        declaration_lines = _ActionDeclarationLines(source, filename)
    line, rng = _action_row_place(decl, loc, name, leaf_name, source, declaration_lines)
    detail = _extract_action_detail(decl)

    mixer = MIXER_NAME_RE.search(name)
    if mixer is not None:
        monitor = (monitors or {}).get(name)
        decl_keyword = (
            _monitor_keyword(monitor[0], monitor[1], source, filename)
            if monitor is not None
            else mixer.group(2)
        )
    elif line is not None:
        decl_keyword = declaration_lines.keyword_at(leaf_name, line)
    else:
        decl_keyword = "action"

    return [
        IvySymbol(
            name=name,
            kind=SymbolKind.Method,
            range=rng,
            detail=detail,
            file_path=filename,
            synthetic=_is_generated_name(name),
            decl_keyword=decl_keyword,
        )
    ]


def _action_row_place(
    decl: Any,
    loc: Any,
    name: str,
    leaf_name: str,
    source: str,
    declaration_lines: _ActionDeclarationLines,
) -> Tuple[Optional[int], Tuple[int, int, int, int]]:
    """Return where an action's row sits: its keyword's line and its range.

    The row sits on the line :func:`_declaration_line` finds, else on the line
    :func:`_loc_to_tuple` gives. A module copy's action finds no keyword line
    here, and the range it gets (that fallback, which can name the module
    body's line or an earlier declaration's) is not where it stays:
    :func:`_place_at_instantiation` overwrites it with the instantiating line,
    and a call's ``source_line`` never reads it, as
    :func:`_extract_refs_from_decl` reads :func:`_instantiation_range` first.
    For any other action a call reference's ``source_line`` is read here, so it
    is always its action's row line.

    Args:
        decl: The ActionDecl.
        loc: The location ``defines()`` gives its name, or None.
        name: Its qualified name.
        leaf_name: Its name after the last dot.
        source: The file's text.
        declaration_lines: The file's ``action`` keyword lines.

    Returns:
        The 1-based line of the declaring keyword (None when none matches) and
        the row's 0-based range.
    """
    line = _declaration_line(decl, loc, name, leaf_name, declaration_lines)
    if line is None:
        return None, _loc_to_tuple(loc, source, name=leaf_name, keyword="action")
    text = source.split("\n")[line - 1]
    return line, (line - 1, 0, line - 1, len(text))


def _declaration_line(
    decl: Any,
    loc: Any,
    name: str,
    leaf_name: str,
    declaration_lines: _ActionDeclarationLines,
) -> Optional[int]:
    """Return the 1-based line of the keyword declaring this action, or None.

    The search starts from the declaration's own line, else its definition's,
    and takes the nearest ``action``/``method`` keyword at or above it whose
    name ends in *leaf_name*. None keeps the line :func:`_loc_to_tuple` gives:
    for a mixer (``a[after1]``), which already sits on its ``before``,
    ``after`` or ``implement`` line; and when no keyword matches. None is also
    the answer for an instance expansion, whose location carries Ivy's
    ``reference`` to the module body: no keyword of the file is its own, and
    its row is placed on its ``instance`` line instead
    (:func:`_place_at_instantiation`).
    """
    if MIXER_NAME_RE.search(name):
        return None
    lineno = getattr(decl, "lineno", None)
    if lineno is None:
        lineno = loc
    if getattr(lineno, "reference", None) is not None:
        return None
    start = getattr(lineno, "line", None)
    if not isinstance(start, int) or start <= 0:
        return None
    return declaration_lines.nearest_at_or_above(leaf_name, start)


def _extract_action_detail(decl: Any) -> Optional[str]:
    """Build a signature detail string from an ActionDecl's formal params/returns."""
    try:
        action_def = decl.args[0]  # ActionDef
        parts = []

        params = getattr(action_def, "formal_params", None)
        if params:
            param_strs = []
            for p in params:
                pname = getattr(p, "rep", str(p))
                # Strip the 'fml:' prefix
                pname = pname.replace("fml:", "")
                sort = getattr(p, "sort", None)
                if sort:
                    param_strs.append(f"{pname}:{sort}")
                else:
                    param_strs.append(pname)
            parts.append("(" + ", ".join(param_strs) + ")")

        returns = getattr(action_def, "formal_returns", None)
        if returns:
            ret_strs = []
            for r in returns:
                rname = getattr(r, "rep", str(r))
                rname = rname.replace("fml:", "")
                sort = getattr(r, "sort", None)
                if sort:
                    ret_strs.append(f"{rname}:{sort}")
                else:
                    ret_strs.append(rname)
            parts.append("returns (" + ", ".join(ret_strs) + ")")

        if parts:
            return " ".join(parts)
    except (IndexError, AttributeError):
        logger.debug("Could not extract action detail from %s", type(decl).__name__)
    return None


def _extract_constant_detail(atom: Any) -> Optional[str]:
    """Build a detail string from a constant/relation's sort and parameter sorts.

    For a relation ``connected(X:cid, Y:cid)`` returns
    ``"(X:cid, Y:cid) : bool"``.  For a plain constant ``val : nat``
    returns ``": nat"``.
    """
    try:
        parts = []
        # Extract parameter sorts (args of the atom, if any)
        args = getattr(atom, "args", None)
        if args and len(args) > 0:
            param_strs = []
            for p in args:
                p_name = (
                    getattr(p, "rep", None) or getattr(p, "relname", None) or str(p)
                )
                p_sort = getattr(p, "sort", None)
                if p_sort:
                    param_strs.append(f"{p_name}:{p_sort}")
                else:
                    param_strs.append(str(p_name))
            parts.append("(" + ", ".join(param_strs) + ")")

        # Extract the sort of the atom itself
        sort = getattr(atom, "sort", None)
        if sort:
            parts.append(f": {sort}")

        if parts:
            return " ".join(parts)
    except (IndexError, AttributeError):
        logger.debug("Could not extract constant detail")
    return None


# ---------------------------------------------------------------------------
# Constant declarations (including relations)
# ---------------------------------------------------------------------------


def _defined_symbols(decl: Any) -> List[Tuple[str, Any, Any]]:
    """Give each name a ConstantDecl declares, with its location and its symbol.

    One keyword can declare several (``individual a, b : t``). Ivy's own operators
    (``relation (X:t < Y:t)``) are no names, and Ivy leaves them out of ``defines()``.
    """
    import ivy.ivy_ast as ia

    if isinstance(decl, ia.ParameterDecl):
        # A parameter with a default wraps its symbol: ``Definition(q, true)``.
        symbols = [decl.mysym()]
    else:
        symbols = list(decl.args)
    defined = {define[0]: define[1] for define in decl.defines()}
    return [
        (symbol.rep, defined[symbol.rep], symbol)
        for symbol in symbols
        if symbol.rep in defined
    ]


def _convert_constant_or_relation(
    decl: Any, filename: str, source: str
) -> List[IvySymbol]:
    """Convert a ConstantDecl, detecting relations (bool sort with args).

    The parser builds a ConstantDecl for ``relation``, ``function``,
    ``individual`` and ``var`` alike, so the keyword is read on the
    declaration's line. When that line cannot answer (a member expanded from an
    instance sits on the ``instance`` line), the shape stands in: ``relation``
    for a boolean sort with arguments, ``function`` for any other sort with
    arguments, ``individual`` with none. A ``parameter`` has a class of its own.
    A further name of an ``individual`` or ``var`` list, on a line of its own, takes
    the keyword before it. Ivy makes a declaration of each name of a ``relation`` or
    ``function`` list, so there the shape stands in.
    """
    import ivy.ivy_ast as ia

    is_parameter = isinstance(decl, ia.ParameterDecl)
    rows = []
    written = None
    for name, loc, symbol in _defined_symbols(decl):
        # Detect relation: a symbol that has args and bool sort
        has_args = len(getattr(symbol, "args", None) or ()) > 0
        is_relation = has_args and str(getattr(symbol, "sort", None)) == "bool"

        if is_parameter:
            decl_keyword = "parameter"
        else:
            if is_relation:
                by_shape = "relation"
            elif has_args:
                by_shape = "function"
            else:
                by_shape = "individual"
            written = (
                _keyword_as_written(
                    source, loc, filename, name, _CONSTANT_DECL_KEYWORDS
                )
                or written
            )
            decl_keyword = written or by_shape

        kw = "relation" if is_relation else "function"
        rows.append(
            IvySymbol(
                name=name,
                kind=SymbolKind.Function if is_relation else SymbolKind.Variable,
                range=_loc_to_tuple(loc, source, name=name, keyword=kw),
                detail=_extract_constant_detail(symbol),
                file_path=filename,
                decl_keyword=decl_keyword,
            )
        )
    return rows


def _convert_constant(
    decl: Any,
    filename: str,
    source: str,
    kind: SymbolKind,
    keyword: str,
    records_sort: bool = False,
) -> List[IvySymbol]:
    """Convert a ConstantDecl subclass (Destructor, Constructor).

    A struct's fields are not declarations of Ivy's parse: :func:`_convert_type`
    gives their rows.

    Args:
        decl: The declaration.
        filename: The originating file path.
        source: The file's text.
        kind: The row's kind.
        keyword: The one keyword the subclass is written with.
        records_sort: Whether the row's detail is the declaration's parameters
            and sort (a destructor's ``(X:o) : t``), as
            :func:`_extract_constant_detail` renders them.

    Returns:
        A row for each name the declaration defines.
    """
    return [
        IvySymbol(
            name=name,
            kind=kind,
            range=_loc_to_tuple(loc, source),
            detail=_extract_constant_detail(symbol) if records_sort else None,
            file_path=filename,
            decl_keyword=keyword,
        )
        for name, loc, symbol in _defined_symbols(decl)
    ]


# ---------------------------------------------------------------------------
# Alias declarations
# ---------------------------------------------------------------------------


def _convert_alias(decl: Any, filename: str, source: str) -> List[IvySymbol]:
    """Convert an AliasDecl to SymbolKind.Variable."""
    defs = decl.defines()
    if not defs:
        return []

    name = defs[0][0]
    loc = defs[0][1] if len(defs[0]) >= 2 else None
    rng = _loc_to_tuple(loc, source, name=name, keyword="alias")

    return [
        IvySymbol(
            name=name,
            kind=SymbolKind.Variable,
            range=rng,
            file_path=filename,
            decl_keyword="alias",
        )
    ]


# ---------------------------------------------------------------------------
# Isolate declarations
# ---------------------------------------------------------------------------


def _convert_isolate(decl: Any, filename: str, source: str) -> List[IvySymbol]:
    """Convert an IsolateDecl to SymbolKind.Namespace."""
    defs = decl.defines()
    if not defs:
        return []

    name = defs[0][0]
    loc = defs[0][1] if len(defs[0]) >= 2 else None
    rng = _loc_to_tuple(loc, source, name=name, keyword="isolate")

    return [
        IvySymbol(
            name=name,
            kind=SymbolKind.Namespace,
            range=rng,
            file_path=filename,
            decl_keyword="isolate",
        )
    ]


# ---------------------------------------------------------------------------
# Module declarations
# ---------------------------------------------------------------------------


def _convert_module(decl: Any, filename: str, source: str) -> List[IvySymbol]:
    """Convert a ModuleDecl to SymbolKind.Module."""
    defs = decl.defines()
    if not defs:
        return []

    name = defs[0][0]
    loc = defs[0][1] if len(defs[0]) >= 2 else None
    rng = _loc_to_tuple(loc, source, name=name, keyword="module")

    return [
        IvySymbol(
            name=name,
            kind=SymbolKind.Module,
            range=rng,
            file_path=filename,
            decl_keyword="module",
        )
    ]


# ---------------------------------------------------------------------------
# Labeled declarations (Axiom, Property, Conjecture)
# ---------------------------------------------------------------------------

# The keyword an unlabelled formula's counter prefix names.
_COUNTER_PREFIX_KEYWORDS = {
    "axiom": "axiom",
    "conj": "conjecture",
    "invar": "invariant",
    "prop": "property",
}


def _convert_labeled(
    decl: Any,
    filename: str,
    source: str,
    kind: SymbolKind,
    keyword: str,
    written_as: Tuple[str, ...] = (),
) -> List[IvySymbol]:
    """Convert a LabeledDecl (Axiom/Property/Conjecture) to the given kind.

    Args:
        decl: The declaration.
        filename: The file being converted.
        source: The full source text.
        kind: The row's kind.
        keyword: The class's keyword, stored when neither the declaration's
            line nor the name's counter prefix says the keyword: an unlabelled
            formula's counter prefix (``invar`` in ``invar3``) gives the keyword
            when the line cannot say it (e.g. a formula expanded at an
            ``instance`` line), with or without *written_as*.
        written_as: The keywords the class can be written with (a
            ConjectureDecl is an ``invariant`` or a ``conjecture``). The one
            that introduces the row's ``[label]`` is stored, else the one that
            starts the line's statement after Ivy's modifiers (an unlabelled
            ``invariant`` is named by Ivy's counter), else the one the
            counter prefix names when the line cannot say it.

    Returns:
        The declaration's row, or none when it defines no name.
    """
    defs = decl.defines()
    if not defs:
        return []

    name = defs[0][0]
    loc = defs[0][1] if len(defs[0]) >= 2 else None
    rng = _loc_to_tuple(loc, source, name=name, keyword=keyword)
    prefix_keyword = None
    if _is_generated_name(name) and not name.endswith("]"):
        prefix_keyword = _COUNTER_PREFIX_KEYWORDS.get(
            get_last_component(name).rstrip("0123456789")
        )
    if written_as:
        decl_keyword = (
            _keyword_as_written(source, loc, filename, name, written_as)
            or _statement_keyword(source, loc, filename, written_as)
            or prefix_keyword
            or keyword
        )
    else:
        decl_keyword = prefix_keyword or keyword

    return [
        IvySymbol(
            name=name,
            kind=kind,
            range=rng,
            file_path=filename,
            synthetic=_is_generated_name(name),
            decl_keyword=decl_keyword,
        )
    ]


# ---------------------------------------------------------------------------
# Definition declarations
# ---------------------------------------------------------------------------


def _convert_definition(decl: Any, filename: str, source: str) -> List[IvySymbol]:
    """Convert a DefinitionDecl to SymbolKind.Function."""
    defs = decl.defines()
    if not defs:
        return []

    name = defs[0][0]
    loc = defs[0][1] if len(defs[0]) >= 2 else None
    leaf_name = get_last_component(name)
    rng = _loc_to_tuple(loc, source, name=leaf_name, keyword="definition")

    return [
        IvySymbol(
            name=name,
            kind=SymbolKind.Function,
            range=rng,
            file_path=filename,
            synthetic=_is_generated_name(name),
            decl_keyword="definition",
        )
    ]


# ---------------------------------------------------------------------------
# Derived declarations
# ---------------------------------------------------------------------------


def _convert_derived(decl: Any, filename: str, source: str) -> List[IvySymbol]:
    """Convert a DerivedDecl to SymbolKind.Function, a row for each name."""
    return [
        IvySymbol(
            name=name,
            kind=SymbolKind.Function,
            range=_loc_to_tuple(
                loc, source, name=get_last_component(name), keyword="derived"
            ),
            file_path=filename,
            decl_keyword="derived",
        )
        for name, loc in decl.defines()
    ]


# ---------------------------------------------------------------------------
# Interpret declarations
# ---------------------------------------------------------------------------


def _convert_interpret(decl: Any, filename: str, source: str) -> List[IvySymbol]:
    """Convert an InterpretDecl to SymbolKind.TypeParameter."""
    defs = decl.defines()
    if not defs:
        return []

    name = defs[0][0]
    loc = defs[0][1] if len(defs[0]) >= 2 else None
    rng = _loc_to_tuple(loc, source, name=name, keyword="interpret")

    return [
        IvySymbol(
            name=name,
            kind=SymbolKind.TypeParameter,
            range=rng,
            file_path=filename,
            synthetic=_is_generated_name(name),
            decl_keyword="interpret",
        )
    ]


# ---------------------------------------------------------------------------
# Schema declarations
# ---------------------------------------------------------------------------


def _convert_schema(decl: Any, filename: str, source: str) -> List[IvySymbol]:
    """Convert a SchemaDecl to SymbolKind.Interface."""
    defs = decl.defines()
    if not defs:
        return []

    symbols: List[IvySymbol] = []
    for defn in defs:
        name = defn[0]
        loc = defn[1] if len(defn) >= 2 else None
        rng = _loc_to_tuple(loc, source, name=name, keyword="schema")
        symbols.append(
            IvySymbol(
                name=name,
                kind=SymbolKind.Interface,
                range=rng,
                file_path=filename,
                decl_keyword="schema",
            )
        )
    return symbols


# ---------------------------------------------------------------------------
# Theorem declarations
# ---------------------------------------------------------------------------


def _convert_theorem(decl: Any, filename: str, source: str) -> List[IvySymbol]:
    """Convert a TheoremDecl to SymbolKind.Property."""
    defs = decl.defines()
    if not defs:
        return []

    symbols: List[IvySymbol] = []
    for defn in defs:
        name = defn[0]
        loc = defn[1] if len(defn) >= 2 else None
        rng = _loc_to_tuple(loc, source, name=name, keyword="theorem")
        symbols.append(
            IvySymbol(
                name=name,
                kind=SymbolKind.Property,
                range=rng,
                file_path=filename,
                decl_keyword="theorem",
            )
        )
    return symbols


# ---------------------------------------------------------------------------
# Instantiate declarations
# ---------------------------------------------------------------------------


def _convert_instantiate(decl: Any, filename: str, source: str) -> List[IvySymbol]:
    """Convert an InstantiateDecl to SymbolKind.Variable, a row for each name."""
    return [
        IvySymbol(
            name=name,
            kind=SymbolKind.Variable,
            range=_loc_to_tuple(loc, source, name=name, keyword="instance"),
            file_path=filename,
            decl_keyword="instance",
        )
        for name, loc in decl.defines()
    ]


# ---------------------------------------------------------------------------
# Mixin declarations (before/after/implement)
# ---------------------------------------------------------------------------


def _convert_mixin(decl: Any, filename: str, source: str) -> List[IvySymbol]:
    """Convert a MixinDecl to SymbolKind.Method with detail showing relationship.

    Mixins (before/after/implement) are action monitors — they execute around
    an action call and can modify state, so they get Method like actions.
    MixinDecl.args[0] is a MixinDef subclass with mixer() and mixee() methods.
    """
    import ivy.ivy_ast as ia

    try:
        mixin_def = decl.args[0] if decl.args else None
        if mixin_def is None:
            return []

        mixee_name = mixin_def.mixee()
        if not mixee_name:
            return []

        # Determine the kind of mixin (before/after/implement)
        if isinstance(mixin_def, ia.MixinAfterDef):
            detail = f"after {mixee_name}"
        elif isinstance(mixin_def, ia.MixinImplementDef):
            detail = f"implement {mixee_name}"
        else:
            detail = f"before {mixee_name}"

        rng = _loc_to_tuple(getattr(decl, "lineno", None), source)

        return [
            IvySymbol(
                name=mixee_name,
                kind=SymbolKind.Method,
                range=rng,
                detail=detail,
                file_path=filename,
                synthetic=_is_generated_name(mixee_name),
                decl_keyword=_monitor_keyword(decl, mixee_name, source, filename),
            )
        ]
    except (IndexError, AttributeError):
        logger.debug("Could not convert MixinDecl in %s", filename)
        return []


def _monitors_by_body_name(decls: Any) -> Dict[str, Tuple[Any, str]]:
    """Map the action each MixinDecl attaches to that MixinDecl and its target.

    The parser emits a monitor as two declarations: an ActionDecl that holds
    the body and a MixinDecl that names it. Only that name ties them together.
    A ``mixin`` statement yields a MixinDecl too, naming an action the source
    declares; :func:`_convert_action` consults this map only for a name Ivy
    generated (``MIXER_NAME_RE``).

    Args:
        decls: The declaration list of one parse.

    Returns:
        ``{attached action name: (MixinDecl, monitored action name)}``.
    """
    import ivy.ivy_ast as ia

    monitors: Dict[str, Tuple[Any, str]] = {}
    for decl in decls:
        if not isinstance(decl, ia.MixinDecl):
            continue
        try:
            mixin_def = decl.args[0]
            body_name, mixee_name = mixin_def.mixer(), mixin_def.mixee()
        except (IndexError, AttributeError):
            logger.debug("Could not read the body and target of a MixinDecl")
            continue
        if body_name and mixee_name:
            monitors[str(body_name)] = (decl, str(mixee_name))
    return monitors


def _monitor_keyword(decl: Any, mixee_name: str, source: str, filename: str) -> str:
    """Return the keyword a monitor is written with.

    Ivy has no class for ``around``: the parser splits it into a before mixin
    and an after mixin, both located on the ``around`` line. So the keyword is
    read on that line, and the mixin's class stands in when the line cannot
    answer. ``implement`` has a class of its own.

    Args:
        decl: The monitor's MixinDecl.
        mixee_name: The name of the action the monitor is attached to.
        source: The full source text.
        filename: The file being converted.

    Returns:
        ``before``, ``after``, ``around`` or ``implement``.
    """
    import ivy.ivy_ast as ia

    mixin_def = decl.args[0]
    if isinstance(mixin_def, ia.MixinImplementDef):
        return "implement"
    by_class = "after" if isinstance(mixin_def, ia.MixinAfterDef) else "before"
    written = _keyword_as_written(
        source,
        getattr(decl, "lineno", None),
        filename,
        mixee_name,
        (by_class, "around"),
    )
    return written or by_class


# ---------------------------------------------------------------------------
# Export/Import declarations
# ---------------------------------------------------------------------------


def _convert_export(decl: Any, filename: str, source: str) -> List[IvySymbol]:
    """Convert an ExportDecl to IvySymbol(s) with kind=Event.

    ExportDecl does not implement ``defines()``; instead we iterate
    ``decl.args`` (list of ExportDef) and extract the action name
    from each ``defn.args[0]`` atom.
    """
    symbols: List[IvySymbol] = []
    rng = _loc_to_tuple(getattr(decl, "lineno", None), source)
    for defn in getattr(decl, "args", []):
        atom = defn.args[0] if getattr(defn, "args", None) else None
        name = _atom_name(atom) if atom else None
        if name:
            symbols.append(
                IvySymbol(
                    name=name,
                    kind=SymbolKind.Event,
                    range=rng,
                    detail=f"export {name}",
                    file_path=filename,
                    decl_keyword="export",
                )
            )
    return symbols


def _convert_import(decl: Any, filename: str, source: str) -> List[IvySymbol]:
    """Convert an ImportDecl to IvySymbol(s) with kind=Event.

    Same structure as ``_convert_export`` but for import declarations.
    """
    symbols: List[IvySymbol] = []
    rng = _loc_to_tuple(getattr(decl, "lineno", None), source)
    for defn in getattr(decl, "args", []):
        atom = defn.args[0] if getattr(defn, "args", None) else None
        name = _atom_name(atom) if atom else None
        if name:
            symbols.append(
                IvySymbol(
                    name=name,
                    kind=SymbolKind.Event,
                    range=rng,
                    detail=f"import {name}",
                    file_path=filename,
                    decl_keyword="import",
                )
            )
    return symbols


# ---------------------------------------------------------------------------
# Native declarations (<<<...>>> C++ blocks)
# ---------------------------------------------------------------------------


def _convert_native(decl: Any, filename: str, source: str) -> List[IvySymbol]:
    """Convert a NativeDecl (<<<...>>> C++ block) to SymbolKind.String.

    Uses the auto-generated label (e.g. 'native3') from NativeDef.args[0].
    """
    try:
        native_def = decl.args[0]
        label_atom = native_def.args[0]
        name = (
            getattr(label_atom, "rep", None)
            or getattr(label_atom, "relname", None)
            or "native"
        )
        rng = _loc_to_tuple(getattr(decl, "lineno", None), source)
        return [
            IvySymbol(
                name=name,
                kind=SymbolKind.String,
                range=rng,
                detail="native",
                file_path=filename,
                synthetic=_is_generated_name(name),
                decl_keyword="native",
            )
        ]
    except (IndexError, AttributeError):
        return []


# ---------------------------------------------------------------------------
# Attribute declarations (attribute foo = bar)
# ---------------------------------------------------------------------------


def _convert_attribute(decl: Any, filename: str, source: str) -> List[IvySymbol]:
    """Convert an AttributeDecl (attribute foo = bar) to SymbolKind.Constant."""
    try:
        attr_def = decl.args[0]
        name_atom = attr_def.args[0]
        val_atom = attr_def.args[1]
        name = (
            getattr(name_atom, "rep", None)
            or getattr(name_atom, "relname", None)
            or str(name_atom)
        )
        val = str(val_atom) if val_atom else ""
        rng = _loc_to_tuple(getattr(decl, "lineno", None), source)
        return [
            IvySymbol(
                name=name,
                kind=SymbolKind.Constant,
                range=rng,
                detail=f"attribute {name} = {val}",
                file_path=filename,
                decl_keyword="attribute",
            )
        ]
    except (IndexError, AttributeError):
        return []


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def is_from_included_file(decl: Any, abs_filename: Optional[str]) -> bool:
    """Return True if *decl* originated from a different file via ``include``.

    When the Ivy parser processes ``include foo``, declarations from
    ``foo.ivy`` are merged into the importing file's AST.  Each AST
    node preserves its original source file in location objects returned
    by ``defines()`` and on inner AST nodes (``lineno.filename``).
    We skip those foreign declarations here because the workspace
    indexer will index the included file separately.
    """
    if abs_filename is None:
        return False

    # Strategies 1-3: the declaration's own location.
    own = _own_location_file(decl)
    if own is not None:
        return os.path.abspath(own) != abs_filename

    # Strategy 4: the declaration itself has no location, so ask its body.
    # An ``after``/``before`` mixin inside an included ``object``/``module``
    # becomes a synthetic ``ActionDecl`` (``o.a[afterN]``) whose own location
    # is absent, but the statements inside it keep theirs: the textual file
    # under ``include``, the instantiation site under ``instance``. Measured
    # on bgp, every such declaration is either all-foreign or all-local
    # (3844 vs 225 of 4069), so "foreign unless some descendant is local" is
    # exact there and errs toward keeping a symbol elsewhere.
    return _all_located_descendants_foreign(decl, abs_filename)


def _own_location_file(decl: Any) -> Optional[str]:
    """Return the file a declaration's own location names, or None.

    Strategy 1: the location ``defines()`` gives, the most reliable. Strategy
    2: the declaration's ``lineno``. Strategy 3: an argument's ``lineno`` (a
    ``TypeDecl`` wraps a ``TypeDef``). A name that cannot be made absolute is
    passed over for the next.
    """
    try:
        defs = decl.defines()
        if defs and len(defs[0]) >= 2:
            name = getattr(defs[0][1], "filename", None)
            if name is not None:
                os.path.abspath(name)
                return name
    except (AttributeError, IndexError, TypeError, ValueError):
        pass

    linenos = [getattr(decl, "lineno", None)]
    linenos.extend(getattr(arg, "lineno", None) for arg in getattr(decl, "args", ()))
    for lineno in linenos:
        if lineno is None:
            continue
        name = getattr(lineno, "filename", None)
        if name is None:
            continue
        try:
            os.path.abspath(name)
        except (TypeError, ValueError):
            continue
        return name
    return None


def _all_located_descendants_foreign(decl: Any, abs_filename: str) -> bool:
    """Return True if *decl* has located descendants and none is in this file."""
    found_foreign = False
    for _lineno, is_local in _located_descendants(decl, abs_filename):
        if is_local:
            return False
        found_foreign = True
    return found_foreign


def _loc_to_tuple(
    loc: Any,
    source: str,
    name: Optional[str] = None,
    keyword: Optional[str] = None,
) -> Tuple[int, int, int, int]:
    """Convert an Ivy location to a 0-based 4-int tuple.

    Uses :func:`ivy_location_to_range` to handle the 1-based to 0-based
    conversion and line-length computation.  When the Ivy AST node has no
    line info (returns line 0), falls back to scanning the source text for
    the *keyword* + *name* pattern to determine the correct line.
    """
    rng = ivy_location_to_range(loc, source)
    if rng.start.line == 0 and rng.end.line == 0 and name and keyword:
        pattern = re.compile(
            r"^\s*" + re.escape(keyword) + r"\s+" + re.escape(name) + r"\b"
        )
        for i, line in enumerate(source.split("\n")):
            if line.lstrip().startswith("#"):
                continue
            if pattern.search(line):
                line_len = len(line)
                return (i, 0, i, line_len)
    return (
        rng.start.line,
        rng.start.character,
        rng.end.line,
        rng.end.character,
    )


def _name_from_args(decl: Any) -> Optional[str]:
    """Try to extract a name from ``decl.args[0].relname``."""
    try:
        return decl.args[0].relname
    except (IndexError, AttributeError):
        logger.debug("Could not extract name from args for %s", type(decl).__name__)
        return None


def _atom_name(atom: Any) -> Optional[str]:
    """Extract a name from an Ivy AST atom node.

    Checks ``relname`` first (preferred), then ``rep`` as fallback.
    Used by export/import converters where the atom is the action reference.
    """
    if atom is None:
        return None
    relname = getattr(atom, "relname", None)
    if relname:
        return relname
    rep = getattr(atom, "rep", None)
    if rep:
        return rep
    return None


# ---------------------------------------------------------------------------
# Declaration keywords read from the source
# ---------------------------------------------------------------------------
# Ivy's parser builds one declaration class for several written keywords, and
# such a class cannot say which keyword declared a symbol. For those classes
# the keyword is read on the declaration's own source line, and the class
# decides only when that line cannot answer. The line answers only when the
# row's name follows a candidate keyword on it, as a declared name or as a
# ``[label]``.

_CONSTANT_DECL_KEYWORDS = ("relation", "function", "individual", "var")

# Written keyword -> stored word. ``instantiate`` is Ivy's other spelling of
# ``instance``.
_OBJECT_DECL_KEYWORDS = {
    "object": "object",
    "isolate": "isolate",
    "instance": "instance",
    "instantiate": "instance",
}

_CONJECTURE_DECL_KEYWORDS = ("invariant", "conjecture")

# Words Ivy accepts before a formula's keyword (``explicit axiom [ax2] ...``).
_FORMULA_MODIFIERS = frozenset({"explicit", "unprovable", "trusted", "temporal"})

_DECLARED_NAME_RE = re.compile(r"\s*([A-Za-z_][\w.]*)")
_LABEL_RE = re.compile(r"\s*\[\s*([A-Za-z_][\w.]*)\s*\]")


@functools.lru_cache(maxsize=1)
def _source_lines(source: str) -> Tuple[str, ...]:
    """Split *source* into lines once for a file, not once for each symbol."""
    return tuple(source.split("\n"))


def _same_file(location_file: str, filename: str) -> bool:
    """Return True if an Ivy location's file is the file being converted.

    A library file is converted under its real path while Ivy keeps the
    spelling it was given, so the real paths decide when the plain ones differ.
    """
    if os.path.abspath(location_file) == os.path.abspath(filename):
        return True
    return os.path.realpath(location_file) == os.path.realpath(filename)


def _code_on_line(source: str, loc: Any, filename: str) -> Optional[str]:
    """Return the line *loc* names, without its comment.

    Args:
        source: The full source text of *filename*.
        loc: An Ivy location.
        filename: The file being converted.

    Returns:
        The line's code, or None when *loc* names no line, a line outside
        *source*, or another file: a location is never read on a line it does
        not name.
    """
    line_number = getattr(loc, "line", None)
    if not isinstance(line_number, int) or line_number <= 0:
        return None
    lines = _source_lines(source)
    if line_number > len(lines):
        return None
    location_file = getattr(loc, "filename", None)
    if location_file and filename and not _same_file(location_file, filename):
        return None
    return lines[line_number - 1].split("#", 1)[0]


def _declared_names(code: str) -> List[str]:
    """List the names a keyword introduces in *code*, the text that follows it.

    One keyword can introduce several names separated by commas. A comma inside
    parentheses separates parameters, not names. A nested scope writes only the
    last component of a dotted name, so that component is what is listed. The
    line's last name is listed even when a parenthesis it opens closes on a later
    line (``instance i : m(t,``).
    """
    names: List[str] = []
    depth = 0
    start = 0
    for index, char in enumerate(code):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        elif char == "," and depth == 0:
            match = _DECLARED_NAME_RE.match(code, start, index)
            if match:
                names.append(get_last_component(match.group(1)))
            start = index + 1
    match = _DECLARED_NAME_RE.match(code, start)
    if match:
        names.append(get_last_component(match.group(1)))
    return names


def _keyword_as_written(
    source: str, loc: Any, filename: str, name: str, candidates: Tuple[str, ...]
) -> Optional[str]:
    """Read which of *candidates* introduces *name* on its declaration's line.

    Args:
        source: The full source text.
        loc: The Ivy location of the declaration.
        filename: The file being converted.
        name: The declared name, dotted or not.
        candidates: The keywords one declaration class can be written with.

    Returns:
        The keyword as written, or None when the line cannot answer (see
        :func:`_code_on_line`) or no candidate on it introduces *name* as a
        declared name or a ``[label]``: a member expanded from a module sits on
        the ``instance`` line, where its name is not written.
    """
    code = _code_on_line(source, loc, filename)
    if code is None:
        return None
    leaf = get_last_component(name)
    # ivy-pattern-exempt: reports WHICH of several keywords is written, anywhere
    # on one line (a declaration can follow its scope's opening brace) and with
    # every name it introduces; a canonical pattern captures the first name of
    # a declaration that starts its line.
    hits = list(re.finditer(r"\b(?:" + "|".join(candidates) + r")\b", code))
    for index, hit in enumerate(hits):
        end = hits[index + 1].start() if index + 1 < len(hits) else len(code)
        text = code[hit.end() : end]
        label = _LABEL_RE.match(text)
        if label is not None and get_last_component(label.group(1)) == leaf:
            return hit.group(0)
        if leaf in _declared_names(text):
            return hit.group(0)
    return None


def _statement_keyword(
    source: str, loc: Any, filename: str, candidates: Tuple[str, ...]
) -> Optional[str]:
    """Return the word of *candidates* that starts the statement on *loc*'s line.

    Ivy's modifiers (``explicit``, ``unprovable``, ``trusted``, ``temporal``)
    may come first. This reads a formula Ivy names by its counter
    (``invariant y = y`` is ``invarN``), whose name is not written.

    Args:
        source: The full source text.
        loc: The Ivy location of the declaration.
        filename: The file being converted.
        candidates: The keywords one declaration class can be written with.

    Returns:
        The keyword, or None when the line cannot answer or starts otherwise.
    """
    code = _code_on_line(source, loc, filename)
    if code is None:
        return None
    for word in code.split():
        if word in _FORMULA_MODIFIERS:
            continue
        return word if word in candidates else None
    return None


# ---------------------------------------------------------------------------
# Reference extraction (Tier 1 — AST-based)
# ---------------------------------------------------------------------------


def extract_references_from_ast(
    ivy_obj: Any, filename: str, source: str
) -> List[SymbolReference]:
    """Extract the call references of a parsed Ivy AST.

    A reference is made for every name a body applies or names that Ivy may
    compile as a call: a ``call`` statement's callee and every inline call (see
    :func:`_extract_calls_from_body`). Each is a candidate whatever the name
    holds; the semantic model keeps only those that name an action. A name the
    parser renamed (``fml:``/``loc:``), an operator, a numeral, a string, a
    ``while`` condition, a formula's label and native code are skipped, except
    a method call through a renamed value whose sort is known (``s.append(c)``,
    ``s`` a formal or a local, ``var`` or ``local``): its reference keeps the
    name as written (``s.append``) and carries its ``receiver``, as the regex
    path's does.

    A call in an action's body is that action's, with its row's line: for a
    module copy's action, the copy's ``instance`` line. Ivy's
    parser makes a monitor's or an ``implement``'s body an action of a generated
    name (``a.b[before12]``) that a MixinDecl pairs with the action it attaches
    to; a call in such a body is a call by that action, with no line. A
    generated name no MixinDecl pairs makes no reference. The parser has already
    prefixed every name declared or called inside an object.

    Args:
        ivy_obj: The result of ``ivy_parser.parse()`` (has ``.decls``).
        filename: The originating file path.
        source: The full source text.

    Returns:
        A list of ``SymbolReference`` instances.
    """
    if ivy_obj is None or not getattr(ivy_obj, "decls", None):
        return []

    references: List[SymbolReference] = []
    abs_filename = os.path.abspath(filename) if filename else filename
    real_path = _memoised_realpath()
    real_filename = real_path(filename) if filename else filename
    monitors = _monitors_by_body_name(ivy_obj.decls)
    declaration_lines = _ActionDeclarationLines(source, filename)
    written_lines = _WrittenLines(source, filename)

    for decl in ivy_obj.decls:
        try:
            if is_from_included_file(decl, abs_filename):
                continue
            refs = _extract_refs_from_decl(
                decl,
                filename,
                source,
                monitors,
                declaration_lines,
                written_lines,
                real_filename,
                real_path,
            )
            references.extend(refs)
        except Exception:
            logger.debug(
                "Failed to extract references from %s in %s",
                type(decl).__name__,
                filename,
                exc_info=True,
            )

    return references


def _extract_refs_from_decl(
    decl: Any,
    filename: str,
    source: str,
    monitors: Dict[str, Tuple[Any, str]],
    declaration_lines: _ActionDeclarationLines,
    written_lines: _WrittenLines,
    owner: str,
    real_path: Callable[[str], str],
) -> List[SymbolReference]:
    """Extract the call references of one AST declaration: an ActionDecl's body.

    A call's ``source_line`` is its action's row line, read as the row's is: a
    module copy's from its instantiating line (:func:`_instantiation_range`),
    any other action's from :func:`_action_row_place`.

    Args:
        decl: One declaration of the file's own.
        filename: The originating file path.
        source: The full source text.
        monitors: :func:`_monitors_by_body_name` of the parse's declarations.
        declaration_lines: The file's ``action`` keyword lines.
        written_lines: Reads the line a node's text is written on.
        owner: The real path of *filename*.
        real_path: ``os.path.realpath``, memoised for the pass
            (:func:`_memoised_realpath`).

    Returns:
        One candidate reference for each name the body applies or names that
        Ivy may compile as a call (:func:`_extract_calls_from_body`; never a
        bare renamed name, a label, a string, native code or a ``while``
        condition), a method call through a formal or a local with its
        receiver; none for any other declaration, nor for a generated name no
        MixinDecl pairs.
    """
    import ivy.ivy_ast as ia

    if not isinstance(decl, ia.ActionDecl):
        return []
    defs = decl.defines()
    if not defs:
        return []
    name = defs[0][0]
    # ActionDecl.args[0] is ActionDef.  The body is either
    # in ActionDef.body (newer Ivy) or ActionDef.args[1] (the RHS).
    try:
        action_def = decl.args[0]
        body = getattr(action_def, "body", None)
        if body is None and len(getattr(action_def, "args", [])) >= 2:
            body = action_def.args[1]
    except (IndexError, AttributeError):
        return []
    if body is None:
        return []
    calls: List[Tuple[str, int, Optional[Receiver]]] = []
    _extract_calls_from_body(
        body, calls, 0, _formal_receivers(action_def), written_lines
    )
    if not calls:
        return []

    if MIXER_NAME_RE.search(name):
        monitor = monitors.get(name)
        if monitor is None:
            logger.debug(
                "No MixinDecl pairs %s in %s; its calls make no reference",
                name,
                filename,
            )
            return []
        # A monitor's or an ``implement``'s body: a call by the action it attaches
        # to, never by the generated name.
        source_name, source_line = monitor[1], None
    else:
        rng = _instantiation_range(decl, owner, source, real_path)
        if rng is None:
            loc = defs[0][1] if len(defs[0]) >= 2 else None
            _, rng = _action_row_place(
                decl, loc, name, get_last_component(name), source, declaration_lines
            )
        source_name, source_line = name, rng[0]
    return [
        SymbolReference(
            source_name=source_name,
            target_name=callee,
            kind="call",
            line=line,
            file_path=filename,
            source_line=source_line,
            receiver=receiver,
        )
        for callee, line, receiver in calls
    ]


def _get_line_number(lineno: Any) -> int:
    """Extract 0-based line number from an Ivy lineno object."""
    if lineno is None:
        return 0
    if isinstance(lineno, int):
        return max(0, lineno - 1)  # Ivy uses 1-based
    line = getattr(lineno, "line", None)
    if line is not None:
        return max(0, int(line) - 1)
    return 0


# A name a body may apply or name: dotted identifier parts. Never an operator
# (``=``, ``+``), a numeral, or a quoted string (Ivy's lexer reads ``"…"`` as a
# symbol, so a string constant is an App or Atom whose rep starts with ``"``).
_CALL_CANDIDATE_RE = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*")

# Ivy's parser renames a body's parameters and returns to ``fml:<name>``, and a
# local (``var`` or ``local``), a ``some`` binder or a thunk to ``loc:<name>``.
# Ivy never reads such a bare name as a call, but a method call through one
# (``fml:s.append``) is a call to the member of the value's sort
# (``ivy_compiler.py:162-200``).
_RENAMED_PREFIXES = ("fml:", "loc:")


def _formal_receivers(action_def: Any) -> Dict[str, Optional[Receiver]]:
    """The receiver of each formal of an action, by its renamed name.

    A formal's sort is Ivy's resolved name as the parse gives it, read as the
    regex path reads it from the action's row detail
    (:func:`_extract_action_detail`): parameters, then returns, the first of a
    repeated name winning; a sort that is no dotted name is unknown.

    Args:
        action_def: An ``ActionDef`` (``formal_params``, ``formal_returns``).

    Returns:
        Each formal's receiver (None when its sort is unknown), by its renamed
        name (``fml:s``).
    """
    from ivy_lsp.core.semantic.method_calls import Receiver, as_sort

    receivers: Dict[str, Optional[Receiver]] = {}
    formals = [
        *(getattr(action_def, "formal_params", None) or ()),
        *(getattr(action_def, "formal_returns", None) or ()),
    ]
    for formal in formals:
        rep = getattr(formal, "rep", None)
        if not isinstance(rep, str) or rep in receivers:
            continue
        written = getattr(formal, "sort", None)
        sort = as_sort(str(written)) if written else None
        receivers[rep] = None if sort is None else Receiver(sort=sort)
    return receivers


def _renamed_call(
    rep: str, receivers: Mapping[str, Optional[Receiver]]
) -> Optional[Tuple[str, Receiver]]:
    """A method call through a renamed value whose sort is known, or None.

    Args:
        rep: An ``App``'s or an ``Atom``'s name as the parse gives it.
        receivers: The receivers in scope, by renamed name.

    Returns:
        The name as written (``s.append`` for ``fml:s.append``) and its
        receiver; None for a name Ivy did not rename, a bare renamed name
        (``fml:c``), or a value whose sort is unknown.
    """
    prefix = next((p for p in _RENAMED_PREFIXES if rep.startswith(p)), None)
    if prefix is None:
        return None
    written = rep[len(prefix) :]
    first, dot, _ = written.partition(".")
    if not dot or not _CALL_CANDIDATE_RE.fullmatch(written):
        return None
    receiver = receivers.get(prefix + first)
    return None if receiver is None else (written, receiver)


class _WrittenLines:
    """The code of the line an Ivy location names, in the file whose text it is.

    A module copy's node is located on its ``instance`` line with a
    ``reference`` to the module's text (:func:`_place_at_instantiation`); that
    reference, followed to its end, names the line the text is written on. The
    converted file's lines are its *source*; another file's are read once.
    """

    def __init__(self, source: str, filename: str) -> None:
        """Read the converted file's *source*; other files when first named."""
        self._source = source
        self._filename = filename
        self._others: Dict[str, Tuple[str, ...]] = {}

    def __call__(self, loc: Any) -> Optional[str]:
        """The line's code without its comment, or None when it is not read.

        Args:
            loc: An Ivy location, or None.

        Returns:
            The code, or None for no location, a line outside its file, or a
            file that cannot be read.
        """
        while getattr(loc, "reference", None) is not None:
            loc = loc.reference
        location_file = getattr(loc, "filename", None)
        if not location_file or _same_file(location_file, self._filename):
            return _code_on_line(self._source, loc, self._filename)
        lines = self._others.get(location_file)
        if lines is None:
            try:
                with open(location_file, encoding="utf-8") as fh:
                    lines = tuple(fh.read().split("\n"))
            except (OSError, UnicodeDecodeError):
                lines = ()
            self._others[location_file] = lines
        line_number = getattr(loc, "line", None)
        if not isinstance(line_number, int) or not 0 < line_number <= len(lines):
            return None
        return lines[line_number - 1].split("#", 1)[0]


def _first_call(written: str, node: Any, written_lines: Optional[_WrittenLines]) -> str:
    """The first call of a chained method call through a value, as the text has it.

    Ivy's parser joins a chain ``v.m(x).n(y)`` into one name and one argument
    list (``compose_atoms``, ``ivy_ast.py:1884-1891``: ``v.m.n`` with ``x, y``),
    the shape of a field chain ``v.f.n(x, y)``; Ivy's compiler tells them apart
    only by what ``m`` is (``compile_field_reference_rec``). The regex path reads
    the text, where the call's ``(`` ends the name, so this reads the names of
    the line the node's text is written on with the regex path's own reader
    (``reference_extraction.written_names``, which joins a bracketed first part
    with its tail, ``(v).m`` as ``v.m``), on the line's code as written, its
    comment cut: when no name written there is *written* whole and some dotted
    one followed by an argument list is a prefix of it, the longest such prefix
    is the first call. A dotted prefix with no argument list is no call: in
    ``(v).f .n(y)`` the name ``v.f`` is a part of the field chain ``v.f.n``,
    which stays whole. Ivy compiles the rest on that call's return
    value, which no ruling types. A chain written across lines keeps its whole
    name, as does a field chain.

    Args:
        written: A renamed value's dotted name as written (``hdr.extend.extend``).
        node: Its ``App`` or ``Atom``.
        written_lines: Reads the line a location names; None reads none.

    Returns:
        The first call's name (``hdr.extend``), else *written*.
    """
    if written.count(".") < 2 or written_lines is None:
        return written
    code = written_lines(getattr(node, "lineno", None))
    if not code:
        return written
    from ivy_lsp.core.parsing.reference_extraction import written_names

    words = list(written_names(code, 0, len(code), reserved_words()))
    if any(word.name == written for word in words):
        return written
    calls = [
        word.name
        for word in words
        if "." in word.name
        and written.startswith(word.name + ".")
        and code[word.end :].lstrip().startswith("(")
    ]
    return max(calls, key=len) if calls else written


def _initialised_receiver(
    value: Any, receivers: Mapping[str, Optional[Receiver]]
) -> Optional[Receiver]:
    """The receiver of a local whose initialiser is *value* (``var w := A(…)``).

    The local takes the sort of the one call, field read or state-variable read
    *value* is: an ``App`` or an ``Atom`` with a dotted name, never one inside
    another term. A name Ivy did not rename gives ``returned_by`` that name, Ivy's
    resolved one; a method call through a formal or a local whose receiver is a
    sort (written, or carried over by a copy) gives the name as written with that
    value's receiver. A formal or a local copied whole (``var w := p``, the bare
    renamed ``fml:p`` with no argument) gives its own receiver, whatever gives it,
    as Ivy gives the copy its source's sort. Anything else is unknown, a member
    read through a local whose sort is inferred among them, as on the regex path.

    Args:
        value: The initialiser's right side.
        receivers: The receivers in scope where it is read, by renamed name.

    Returns:
        The local's receiver, or None when its sort is unknown.
    """
    import ivy.ivy_ast as ia

    from ivy_lsp.core.semantic.method_calls import Receiver

    rep = getattr(value, "rep", None)
    if not isinstance(value, (ia.App, ia.Atom)) or not isinstance(rep, str):
        return None
    if rep.startswith(_RENAMED_PREFIXES):
        if "." not in rep and not getattr(value, "args", None):
            return receivers.get(rep)
        call = _renamed_call(rep, receivers)
        if call is None or call[1].returned_by is not None:
            return None
        return Receiver(returned_by=call[0], returned_receiver=call[1])
    if _CALL_CANDIDATE_RE.fullmatch(rep):
        return Receiver(returned_by=rep)
    return None


def _bound_receiver(
    binding: Any, receivers: Mapping[str, Optional[Receiver]]
) -> Tuple[Optional[str], Optional[Receiver]]:
    """The name a ``LocalAction`` binds and its receiver.

    A binding is the local's ``App`` (``var v : S``) or an ``AssignAction``
    whose left side it is (``var v := A(…)``, ``var v : S := A(…)``). A
    written sort is the local's, Ivy's resolved name; one that is no dotted
    name is unknown. With none, the initialiser decides
    (:func:`_initialised_receiver`).

    Args:
        binding: One of a ``LocalAction``'s arguments before its body.
        receivers: The receivers in scope where the binding is read.

    Returns:
        The renamed name (``loc:v``), or None when the binding names none, and
        its receiver, or None when its sort is unknown.
    """
    import ivy.ivy_actions as iact

    from ivy_lsp.core.semantic.method_calls import Receiver, as_sort

    local, value = binding, None
    if isinstance(binding, iact.AssignAction) and binding.args:
        local = binding.args[0]
        value = binding.args[1] if len(binding.args) > 1 else None
    rep = getattr(local, "rep", None)
    if not isinstance(rep, str):
        return None, None
    written = getattr(local, "sort", None)
    if written:
        sort = as_sort(str(written))
        return rep, None if sort is None else Receiver(sort=sort)
    if value is None:
        return rep, None
    return rep, _initialised_receiver(value, receivers)


def _without_binders(
    some: Any, receivers: Mapping[str, Optional[Receiver]]
) -> Mapping[str, Optional[Receiver]]:
    """*receivers* with a ``some``'s binders hidden: their sorts are never read.

    The regex path skips every name a ``some`` binder starts, so the binder hides
    a local of its name (``var`` or ``local``) where it is bound, and a call
    through it is no candidate.

    Args:
        some: A ``Some`` or a ``SomeExpr`` (``params()`` are its binders).
        receivers: The receivers in scope outside it.

    Returns:
        *receivers* with each binder's renamed name unknown.
    """
    binders = [getattr(p, "rep", None) for p in some.params()]
    hidden = [rep for rep in binders if isinstance(rep, str)]
    if not hidden:
        return receivers
    return {**receivers, **dict.fromkeys(hidden)}


def _extract_calls_from_body(
    body: Any,
    calls: List[Tuple[str, int, Optional[Receiver]]],
    line: int = 0,
    receivers: Optional[Mapping[str, Optional[Receiver]]] = None,
    written_lines: Optional[_WrittenLines] = None,
) -> None:
    """Recursively collect every name an action body applies or names.

    Ivy compiles every action named inside a body as a call: a ``call``
    statement's callee, and an inline call (an assignment's right side, a
    ``var`` initialiser, a nested application, a ``call``'s arguments, a
    condition, a requirement, an action named without parentheses). This
    extractor cannot tell an action from a function or an individual, so every
    ``App`` or ``Atom`` whose name is a dotted identifier is a candidate; the
    semantic model keeps only the candidates that name an action. Skipped: an
    operator, a numeral, a quoted string, a bare name the parser renamed
    (``fml:``/``loc:``), a ``while`` loop's condition, invariants and
    ``decreases`` clauses (Ivy refuses a call there), a formula's label, native
    code (``<<< … >>>``, whose back-quoted names Ivy never compiles as calls),
    and the method name of a ``MethodCall`` (only its receiver and the method's
    arguments are walked).

    A dotted renamed name is a method call through a formal or a local
    (``fml:s.append``). It is a candidate when that value's sort is known, a
    formal's or a local's (``var`` or ``local``), the local's bound by its
    ``LocalAction`` for the action's body (:func:`_bound_receiver`); it keeps
    the name as written (``s.append``) with its receiver; a chained call through
    it (``s.append(c).append(c)``, one name in Ivy's parse) keeps its first
    call's name, as the text writes it (:func:`_first_call`). Through a value
    whose sort is unknown, such as a ``some`` binder's, it is skipped, as the
    regex path skips it. A ``while some`` binder is hidden in the loop's body
    too, as the regex path hides there each binder it reads (its module
    docstring lists those it does not).

    Args:
        body: An action body, or a node inside one.
        calls: Receives ``(name, 0-based line, receiver)`` for each candidate,
            the receiver None for a name Ivy did not rename.
        line: The 0-based line of the nearest enclosing node that has one; a
            node with no line of its own takes it.
        receivers: The receivers in scope, by renamed name (``fml:s``,
            ``loc:v``); None for none.
        written_lines: Reads the line a node's text is written on, for a
            chained call; None keeps every name whole.
    """
    if body is None:
        return

    try:
        import ivy.ivy_actions as iact
        import ivy.ivy_ast as ia
    except ImportError:
        return

    if receivers is None:
        receivers = {}

    lineno = getattr(body, "lineno", None)
    if lineno is not None:
        line = _get_line_number(lineno)

    if isinstance(body, iact.NativeAction):
        # Native code: Ivy passes a back-quoted name to the native text as a
        # term, never as a call (``compile_native_arg``).
        return

    if isinstance(body, iact.WhileAction):
        # Only the loop's body: never its condition, invariants or decreases.
        # A ``while some`` binder is bound in the body, where the parser renames
        # it as in an ``if some``'s then-block; its sort is never read.
        condition, loop_body = body.args[0], body.args[1]
        if isinstance(condition, ia.Some):
            receivers = _without_binders(condition, receivers)
        _extract_calls_from_body(loop_body, calls, line, receivers, written_lines)
        return

    if isinstance(body, ia.MethodCall):
        # The receiver and the method's arguments, never the method's own name.
        receiver, method = body.args[0], body.args[1]
        _extract_calls_from_body(receiver, calls, line, receivers, written_lines)
        for arg in getattr(method, "args", []):
            _extract_calls_from_body(arg, calls, line, receivers, written_lines)
        return

    if isinstance(body, ia.LabeledFormula):
        # A requirement's label (``[lbl]``, or the parser's ``asrt1``) names the
        # formula, never an action; only the formula is walked.
        _extract_calls_from_body(body.formula, calls, line, receivers, written_lines)
        return

    if isinstance(body, iact.LocalAction) and body.args:
        # Each binding is read where it is written, its initialiser before the
        # name is bound; the names it binds are known in the body alone.
        bound = dict(receivers)
        for binding in body.args[:-1]:
            _extract_calls_from_body(binding, calls, line, receivers, written_lines)
            name, bound_receiver = _bound_receiver(binding, receivers)
            if name is not None:
                bound[name] = bound_receiver
        _extract_calls_from_body(body.args[-1], calls, line, bound, written_lines)
        return

    if (
        isinstance(body, iact.IfAction)
        and len(body.args) >= 2
        and isinstance(body.args[0], ia.Some)
    ):
        # An ``if some`` binder is bound through the condition and the
        # then-block, never the else-block.
        condition, then_block, *else_block = body.args
        hidden = _without_binders(condition, receivers)
        _extract_calls_from_body(condition, calls, line, hidden, written_lines)
        _extract_calls_from_body(then_block, calls, line, hidden, written_lines)
        for arg in else_block:
            _extract_calls_from_body(arg, calls, line, receivers, written_lines)
        return

    if isinstance(body, (ia.Some, ia.SomeExpr)):
        receivers = _without_binders(body, receivers)

    if isinstance(body, (ia.App, ia.Atom)):
        rep = body.rep
        if isinstance(rep, str):
            if rep.startswith(_RENAMED_PREFIXES):
                call = _renamed_call(rep, receivers)
                if call is not None:
                    name = _first_call(call[0], body, written_lines)
                    calls.append((name, line, call[1]))
            elif _CALL_CANDIDATE_RE.fullmatch(rep):
                calls.append((rep, line, None))

    # Recurse into compound actions (Sequence, IfAction, etc.) and into terms.
    for arg in getattr(body, "args", []):
        _extract_calls_from_body(arg, calls, line, receivers, written_lines)
