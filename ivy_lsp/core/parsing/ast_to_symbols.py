"""Convert Ivy AST declarations to IvySymbol trees.

Walks the flat declaration list produced by ``ivy_parser.parse()`` and
emits a list of :class:`IvySymbol` instances.  Dot-prefixed names
(produced by the parser for nested ``object`` bodies) are reassembled
into a parent/child hierarchy via :func:`_reconstruct_hierarchy`.
"""

from __future__ import annotations

import functools
import logging
import os
import re
from bisect import bisect_right
from dataclasses import replace
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from lsprotocol.types import SymbolKind

from ivy_lsp.core.parsing.fallback_scanner import _read_dotted_name
from ivy_lsp.core.parsing.symbols import IvySymbol, SymbolReference
from ivy_lsp.core.parsing.token_stream import tokenize_ivy
from ivy_lsp.core.patterns import IVY_NUMBERED_LABEL_RE, MIXER_NAME_RE
from ivy_lsp.infra.utils.name_utils import get_last_component
from ivy_lsp.infra.utils.position_utils import ivy_location_to_range

logger = logging.getLogger(__name__)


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

    Returns:
        A list of top-level ``IvySymbol`` instances with nested children.
    """
    if ivy_obj is None or not hasattr(ivy_obj, "decls"):
        return []

    flat_symbols: List[IvySymbol] = []
    abs_filename = os.path.abspath(filename) if filename else filename
    declaration_lines = _ActionDeclarationLines(source, filename)
    monitors = _monitors_by_body_name(ivy_obj.decls)
    for decl in ivy_obj.decls:
        try:
            if is_from_included_file(decl, abs_filename):
                continue
            syms = _convert_decl(decl, filename, source, declaration_lines, monitors)
            _anchor_unlocated_symbols(syms, decl, abs_filename, source)
            flat_symbols.extend(syms)
        except Exception:
            logger.warning(
                "Failed to convert declaration %s in %s; symbol will be missing from outline",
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
    for owner, decls in groups.items():
        source = read_source(owner)
        if source is None:
            continue
        declaration_lines = _ActionDeclarationLines(source, owner)
        flat: List[IvySymbol] = []
        for decl in decls:
            try:
                syms = _convert_decl(decl, owner, source, declaration_lines, monitors)
                _anchor_unlocated_symbols(syms, decl, owner, source)
                _place_at_instantiation(syms, decl, owner, source)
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
    syms: List[IvySymbol], decl: Any, owner: str, source: str
) -> None:
    """Put a declaration Ivy placed by instantiating a module on that line.

    Ivy gives such a declaration the instantiating statement's location, with
    a ``reference`` to the module body (``vector[t].append`` at
    ``collections.ivy:160``, ``instantiate array(domain,range)``). The
    converters may read another line for it (an action with no ``defines()``
    location falls to the first ``action append`` in the file's text, the
    module body's), so the statement's line is set on its symbols. A
    declaration written in the library carries no reference and keeps its
    line.
    """
    lineno = getattr(decl, "lineno", None)
    if lineno is None or getattr(lineno, "reference", None) is None:
        return
    name = getattr(lineno, "filename", None)
    if not name or os.path.realpath(name) != owner:
        return
    rng = ivy_location_to_range(lineno, source)
    placed = (rng.start.line, rng.start.character, rng.end.line, rng.end.character)
    if placed == _NO_RANGE:
        return
    for sym in syms:
        sym.range = placed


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
) -> List[IvySymbol]:
    """Dispatch a single declaration to the appropriate handler.

    *monitors* is :func:`_monitors_by_body_name` of the declaration list *decl*
    belongs to; without it a monitor's body stores the kind its name carries.

    Returns a (possibly empty) list of flat ``IvySymbol`` instances.
    """
    import ivy.ivy_ast as ia

    if isinstance(decl, ia.ObjectDecl):
        return _convert_object(decl, filename, source)
    if isinstance(decl, ia.ActionDecl):
        return _convert_action(decl, filename, source, declaration_lines, monitors)
    if isinstance(decl, ia.TypeDecl):
        return _convert_type(decl, filename, source)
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
            decl, filename, source, SymbolKind.Field, keyword="destructor"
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


def _convert_type(decl: Any, filename: str, source: str) -> List[IvySymbol]:
    """Convert a TypeDecl to one IvySymbol (SymbolKind.Class).

    For enum types (``type sk = {a, b}``), includes a detail string
    listing the variant names.
    """
    defs = decl.defines()
    if not defs:
        return []

    name = defs[0][0]
    loc = defs[0][1] if len(defs[0]) >= 2 else None
    rng = _loc_to_tuple(loc, source, name=name, keyword="type")
    detail = _extract_enum_detail(decl)

    return [
        IvySymbol(
            name=name,
            kind=SymbolKind.Class,
            range=rng,
            detail=detail,
            file_path=filename,
            decl_keyword="type",
        )
    ]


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
    """The lines of one file's ``action``/``method`` keywords, by the leaf each declares.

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
    line = _declaration_line(decl, loc, name, leaf_name, declaration_lines)
    if line is None:
        rng = _loc_to_tuple(loc, source, name=leaf_name, keyword="action")
    else:
        text = source.split("\n")[line - 1]
        rng = (line - 1, 0, line - 1, len(text))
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
    ``after`` or ``implement`` line; for an instance expansion, whose location
    carries Ivy's ``reference`` to the module body and which another module of
    the same file could otherwise claim; and when no keyword matches.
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
    """
    import ivy.ivy_ast as ia

    defs = decl.defines()
    if not defs:
        return []

    name = defs[0][0]
    loc = defs[0][1] if len(defs[0]) >= 2 else None
    is_parameter = isinstance(decl, ia.ParameterDecl)

    # Detect relation: ConstantDecl whose atom has args and bool sort
    kind = SymbolKind.Variable
    detail: Optional[str] = None
    has_args = False
    try:
        # A parameter with a default wraps its symbol: ``Definition(q, true)``.
        arg0 = decl.mysym() if is_parameter else decl.args[0]
        has_args = hasattr(arg0, "args") and len(arg0.args) > 0
        sort = getattr(arg0, "sort", None)
        if has_args and str(sort) == "bool":
            kind = SymbolKind.Function
        # Extract sort info for the detail string
        detail = _extract_constant_detail(arg0)
    except (IndexError, AttributeError):
        logger.debug("Could not determine relation kind for %s", type(decl).__name__)

    kw = "relation" if kind == SymbolKind.Function else "function"
    rng = _loc_to_tuple(loc, source, name=name, keyword=kw)

    if is_parameter:
        decl_keyword = "parameter"
    else:
        if kind == SymbolKind.Function:
            by_shape = "relation"
        elif has_args:
            by_shape = "function"
        else:
            by_shape = "individual"
        written = _keyword_as_written(
            source, loc, filename, name, _CONSTANT_DECL_KEYWORDS
        )
        decl_keyword = written or by_shape

    return [
        IvySymbol(
            name=name,
            kind=kind,
            range=rng,
            detail=detail,
            file_path=filename,
            decl_keyword=decl_keyword,
        )
    ]


def _convert_constant(
    decl: Any,
    filename: str,
    source: str,
    kind: SymbolKind,
    keyword: str,
) -> List[IvySymbol]:
    """Convert a ConstantDecl subclass (Destructor, Constructor).

    *keyword* is the one keyword the subclass is written with.
    """
    defs = decl.defines()
    if not defs:
        return []

    name = defs[0][0]
    loc = defs[0][1] if len(defs[0]) >= 2 else None
    rng = _loc_to_tuple(loc, source)

    return [
        IvySymbol(
            name=name,
            kind=kind,
            range=rng,
            file_path=filename,
            decl_keyword=keyword,
        )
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
    """Convert a DerivedDecl to SymbolKind.Function."""
    defs = decl.defines()
    if not defs:
        return []

    name = defs[0][0]
    loc = defs[0][1] if len(defs[0]) >= 2 else None
    leaf_name = get_last_component(name)
    rng = _loc_to_tuple(loc, source, name=leaf_name, keyword="derived")

    return [
        IvySymbol(
            name=name,
            kind=SymbolKind.Function,
            range=rng,
            file_path=filename,
            decl_keyword="derived",
        )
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
    """Convert an InstantiateDecl to SymbolKind.Variable."""
    defs = decl.defines()
    if not defs:
        return []

    name = defs[0][0]
    loc = defs[0][1] if len(defs[0]) >= 2 else None
    rng = _loc_to_tuple(loc, source, name=name, keyword="instance")

    return [
        IvySymbol(
            name=name,
            kind=SymbolKind.Variable,
            range=rng,
            file_path=filename,
            decl_keyword="instance",
        )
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
    """Extract symbol references (calls, instances, monitors) from a parsed Ivy AST.

    Args:
        ivy_obj: The result of ``ivy_parser.parse()`` (has ``.decls``).
        filename: The originating file path.
        source: The full source text.

    Returns:
        A list of ``SymbolReference`` instances.
    """
    if ivy_obj is None or not hasattr(ivy_obj, "decls"):
        return []

    references: List[SymbolReference] = []
    abs_filename = os.path.abspath(filename) if filename else filename

    for decl in ivy_obj.decls:
        try:
            if is_from_included_file(decl, abs_filename):
                continue
            refs = _extract_refs_from_decl(decl, filename)
            references.extend(refs)
        except Exception:
            logger.debug(
                "Failed to extract references from %s in %s",
                type(decl).__name__,
                filename,
                exc_info=True,
            )

    return references


def _extract_refs_from_decl(decl: Any, filename: str) -> List[SymbolReference]:
    """Extract references from a single AST declaration."""
    import ivy.ivy_ast as ia

    refs: List[SymbolReference] = []

    # 3a: CALLS from ActionDecl bodies
    if isinstance(decl, ia.ActionDecl):
        defs = decl.defines()
        if defs:
            action_name = defs[0][0]
            # ActionDecl.args[0] is ActionDef.  The body is either
            # in ActionDef.body (newer Ivy) or ActionDef.args[1] (the RHS).
            try:
                action_def = decl.args[0]
                body = getattr(action_def, "body", None)
                if body is None and len(getattr(action_def, "args", [])) >= 2:
                    body = action_def.args[1]
                if body is not None:
                    _extract_calls_from_body(body, action_name, filename, refs)
            except (IndexError, AttributeError):
                pass

    # 3b: USES from InstantiateDecl
    if isinstance(decl, ia.InstantiateDecl):
        defs = decl.defines()
        if defs:
            inst_name = defs[0][0]
            try:
                # args[0] is the instantiation expression (AppExpr or similar)
                app = decl.args[0]
                module_name = _atom_name(app) or getattr(app, "relname", None)
                if module_name:
                    lineno = getattr(decl, "lineno", None)
                    line = _get_line_number(lineno)
                    refs.append(
                        SymbolReference(
                            source_name=inst_name,
                            target_name=str(module_name),
                            kind="instance",
                            line=line,
                            file_path=filename,
                        )
                    )
            except (IndexError, AttributeError):
                pass

    # 3c: MONITORS from MixinDecl
    # MixinDecl.args[0] is MixinBeforeDef/MixinAfterDef, which has:
    #   args[0] = mixer Atom (e.g. connect[before2])
    #   args[1] = mixee Atom (e.g. connect)
    if isinstance(decl, ia.MixinDecl):
        try:
            mixin_def = decl.args[0] if decl.args else None
            if mixin_def is not None:
                mixin_args = getattr(mixin_def, "args", [])
                mixer_atom = mixin_args[0] if len(mixin_args) >= 1 else None
                mixee_atom = mixin_args[1] if len(mixin_args) >= 2 else None

                mixer_name = _atom_name(mixer_atom) if mixer_atom else None
                mixee_name = _atom_name(mixee_atom) if mixee_atom else None

                if mixer_name and mixee_name:
                    lineno = getattr(decl, "lineno", None)
                    line = _get_line_number(lineno)
                    refs.append(
                        SymbolReference(
                            source_name=str(mixer_name),
                            target_name=str(mixee_name),
                            kind="monitor",
                            line=line,
                            file_path=filename,
                        )
                    )
        except (IndexError, AttributeError):
            pass

    return refs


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


def _extract_calls_from_body(
    body: Any, action_name: str, filename: str, refs: List[SymbolReference]
) -> None:
    """Recursively extract call references from an action body AST node."""
    if body is None:
        return

    try:
        import ivy.ivy_actions as iact
    except ImportError:
        return

    # CallAction: explicit call
    if isinstance(body, getattr(iact, "CallAction", type(None))):
        try:
            callee = body.args[0]
            callee_name = _atom_name(callee) or getattr(callee, "relname", None)
            if callee_name:
                lineno = getattr(body, "lineno", None)
                line = _get_line_number(lineno)
                refs.append(
                    SymbolReference(
                        source_name=action_name,
                        target_name=str(callee_name),
                        kind="call",
                        line=line,
                        file_path=filename,
                    )
                )
        except (IndexError, AttributeError):
            pass

    # AssignAction: check RHS for applications (function calls)
    if isinstance(body, getattr(iact, "AssignAction", type(None))):
        try:
            # RHS is args[1] typically
            if len(body.args) >= 2:
                rhs = body.args[1]
                rhs_name = _atom_name(rhs) or getattr(rhs, "relname", None)
                if rhs_name and hasattr(rhs, "args") and rhs.args:
                    lineno = getattr(body, "lineno", None)
                    line = _get_line_number(lineno)
                    refs.append(
                        SymbolReference(
                            source_name=action_name,
                            target_name=str(rhs_name),
                            kind="call",
                            line=line,
                            file_path=filename,
                        )
                    )
        except (IndexError, AttributeError):
            pass

    # Recurse into compound actions (Sequence, IfAction, WhileAction, etc.)
    for arg in getattr(body, "args", []):
        _extract_calls_from_body(arg, action_name, filename, refs)
