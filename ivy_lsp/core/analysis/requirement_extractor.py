"""Full-mode requirement extraction from Ivy AST bodies.

Walks ``ActionDecl`` bodies in the parsed AST to find ``RequiresAction``,
``EnsuresAction``, ``AssumeAction``, ``AssertAction``, ``AssignAction``,
``HavocAction`` (``x := *``) and ``CallAction`` (``call x := f(y)``) nodes.
Cross-references ``MixinDecl`` entries to resolve which action each monitor is
attached to.

A requirement is the statement as written, read once where it stands: a module's
statements are read in the module's own body, whether or not anything instantiates
it, and the copies an ``instance`` line expands into the file are passed over.
"""

from __future__ import annotations

import dataclasses
import os
import re
from typing import TYPE_CHECKING, Any, Dict, FrozenSet, List, Optional, Sequence, Tuple

from ivy_lsp.core.analysis.generating_sense import (
    antecedent_of_tree,
    conjuncts_of_tree,
    demand_of,
    demand_of_else,
    demanded_sense,
)
from ivy_lsp.core.analysis.requirement_graph import (
    RequirementNode,
    StateWrite,
    number_requirements,
)
from ivy_lsp.core.parsing.ast_to_symbols import is_from_included_file
from ivy_lsp.core.parsing.object_scopes import DeclarationScopes, innermost_declared
from ivy_lsp.core.patterns import MIXER_NAME_RE
from ivy_lsp.infra.observability import get_logger

if TYPE_CHECKING:
    from ivy_lsp.core.analysis.test_scope import ExportImportInfo

logger = get_logger(__name__)


@dataclasses.dataclass
class _FileRead:
    """One file's reading: where its statements are, and what they gave so far.

    Attributes:
        filepath: The file, as each row names it.
        abs_filepath: Its absolute path, or None.
        source_lines: Its lines.
        requirements: The requirement rows, added to in place.
        writes: The assignments, added to in place.
    """

    filepath: str
    abs_filepath: Optional[str]
    source_lines: List[str]
    requirements: List[RequirementNode]
    writes: List[StateWrite]


@dataclasses.dataclass(frozen=True)
class _Container:
    """The file, or one ``module`` in it, whose declarations are being read.

    Attributes:
        path: The names of the module and of the bodies around it; ``()`` for the
            file.
        mixin_map: Each monitor's own action and the action it watches, both named
            as Ivy names them inside the container.
        declared: The whole names of the actions the container and those around it
            declare.
        parameters: The whole names of the parameters of the module and of those
            around it.
    """

    path: Tuple[str, ...]
    mixin_map: Dict[str, str]
    declared: FrozenSet[str]
    parameters: FrozenSet[str] = frozenset()


@dataclasses.dataclass(frozen=True)
class _Place:
    """Where a statement stands: the action it is for, and the tests around it.

    Attributes:
        monitor_action: The action, by its declared name.
        mixin_kind: How the body belongs to it.
        conditions: The tests around the statement, outermost first, as a row stores
            them.
        demands: What each of those tests demands of ``_generating``.
    """

    monitor_action: str
    mixin_kind: str
    conditions: Tuple[Dict[str, str], ...] = ()
    demands: Tuple[FrozenSet[str], ...] = ()

    def inside(self, kind: str, test: Any) -> "_Place":
        """The place inside one more test; *test* is None for ``if *``'s."""
        text = "*" if test is None else _text_of(test)
        conjuncts = conjuncts_of_tree(test)
        demand = demand_of_else if kind == "else" else demand_of
        return dataclasses.replace(
            self,
            conditions=(*self.conditions, {"kind": kind, "text": text}),
            demands=(*self.demands, demand(conjuncts)),
        )


def extract_requirements_full(
    ast_obj: Any,
    filepath: str,
    source: str,
) -> Tuple[List[RequirementNode], List[StateWrite]]:
    """Extract all requirements from AST using full parser.

    Args:
        ast_obj: Ivy's syntax tree of the file.
        filepath: The file, as each row names it.
        source: Its text.

    Returns:
        A tuple of (requirements, writes), the assignments of every body. A module
        body's assignments are written at the ``instance`` lines that expand it, by
        the instance's action.
    """
    if ast_obj is None or not hasattr(ast_obj, "decls"):
        return [], []

    read = _FileRead(
        filepath=filepath,
        abs_filepath=os.path.abspath(filepath) if filepath else None,
        source_lines=source.split("\n"),
        requirements=[],
        writes=[],
    )
    scopes = DeclarationScopes(source, filepath)
    whole_file = _Container(
        path=(),
        mixin_map=_build_mixin_map(ast_obj, filepath),
        declared=_action_names(ast_obj, (), scopes),
    )
    _read_declarations(ast_obj, whole_file, read, scopes)
    return number_requirements(read.requirements), read.writes


def _read_declarations(
    holder: Any,
    container: _Container,
    read: _FileRead,
    scopes: Optional[DeclarationScopes],
) -> None:
    """Read each of the file's own declarations in *holder*, modules included."""
    import ivy.ivy_ast as ia

    for decl in holder.decls:
        if is_from_included_file(decl, read.abs_filepath):
            continue
        try:
            if isinstance(decl, ia.ModuleDecl):
                _read_module(decl, container, read, scopes)
            else:
                _process_decl(decl, container, read, scopes)
        except Exception:
            logger.warning(
                "Failed to extract requirements from %s in %s",
                type(decl).__name__,
                read.filepath,
                exc_info=True,
            )


def _read_module(
    decl: Any,
    around: _Container,
    read: _FileRead,
    scopes: Optional[DeclarationScopes],
) -> None:
    """Read a module's body, as it is written and not as an instance expands it.

    Its name keeps those of every object around it, as an action's does (*scopes*,
    None for a module in a module's body).
    """
    name = decl.defines()[0][0]
    if scopes is not None:
        name = scopes.qualified_declaration(name, decl)
    header, body = decl.args[0].args[:2]
    path = (*around.path, *name.split("."))
    module = _Container(
        path=path,
        mixin_map=_build_mixin_map(body, read.filepath),
        declared=around.declared | _action_names(body, path),
        parameters=around.parameters
        | {".".join([*path, parameter.rep]) for parameter in header.args},
    )
    # The assignments are read where the module is instantiated.
    _read_declarations(body, module, dataclasses.replace(read, writes=[]), None)


def _action_names(
    holder: Any,
    path: Tuple[str, ...],
    scopes: Optional[DeclarationScopes] = None,
) -> FrozenSet[str]:
    """Name every action declared in *holder*, by the bodies at *path* around it.

    With the file's *scopes*, a name also keeps those of the objects a ``...``
    continuation's parse left off.
    """
    import ivy.ivy_ast as ia

    names = set()
    for decl in holder.decls:
        if isinstance(decl, ia.ActionDecl):
            for defined in decl.defines() or ():
                name = defined[0]
                if MIXER_NAME_RE.match(name):
                    continue
                if scopes is not None:
                    name = scopes.qualified_declaration(name, decl)
                names.add(".".join([*path, name]))
    return frozenset(names)


def extract_requirements(
    source: str,
    filepath: str,
    *,
    ast: Any = None,
) -> Tuple[List[RequirementNode], List[StateWrite]]:
    """Dispatch to full (AST-based) or light-mode requirement extraction.

    The choice is entirely driven by ``ast``: ``ast is not None`` selects
    ``extract_requirements_full``, otherwise ``extract_requirements_light``
    is used. Callers must compute ``ast`` as
    ``result.ast if (result.success and result.ast is not None) else None``
    (matching ``deep_indexer.py``'s guard) rather than gating on
    ``result.success`` alone -- a successful parse whose ``result.ast`` is
    unexpectedly ``None`` must fall through to light mode, not reach
    ``extract_requirements_full(None, ...)``, which silently returns no
    requirements at all.

    Callers keep their own try/except and graph-mutation policy; this
    dispatcher only decides the tier.

    Returns:
        A tuple of (requirements, writes), same shape as
        ``extract_requirements_full``/``extract_requirements_light``.
    """
    if ast is not None:
        return extract_requirements_full(ast, filepath, source)

    from ivy_lsp.core.analysis.light_mode_extractor import extract_requirements_light

    return extract_requirements_light(source, filepath)


def extract_exports_imports_full(
    ast_obj: Any,
    filepath: str,
    source: str,
) -> "ExportImportInfo":
    """Extract the file's own export/import declarations from its full AST.

    Walks ``ast_obj.decls`` looking for ``ExportDecl`` and ``ImportDecl``
    nodes, and keeps only those located in *filepath* itself: the parser
    merges every included file's declarations into this AST, and those
    belong to the included file's own row, so they are skipped here.  An
    ``instance`` line expands its module's declarations into this file at
    the ``instance`` line, so those count as the file's own and are kept
    at that line.  A declaration that carries no file name is kept.

    Falls back to light-mode regex extraction if the ``ivy`` package is
    not importable.

    Args:
        ast_obj: The parsed AST of *filepath*, or ``None``.
        filepath: The path the file was parsed under, spelled exactly as
            it was given to the parser (declarations are matched to it by
            ``os.path.abspath``, not by resolved path).
        source: The file's source text, used by the light-mode fallback.

    Returns:
        An ``ExportImportInfo`` with names and 0-based line numbers.
    """
    from ivy_lsp.core.analysis.test_scope import ExportImportInfo

    if ast_obj is None or not hasattr(ast_obj, "decls"):
        return ExportImportInfo(file=filepath)

    try:
        import ivy.ivy_ast as ia
    except ImportError:
        from ivy_lsp.core.analysis.light_mode_extractor import (
            extract_exports_imports_light,
        )

        return extract_exports_imports_light(source, filepath)

    abs_filepath = os.path.abspath(filepath)
    exports: List[str] = []
    imports: List[str] = []
    export_lines: Dict[str, int] = {}
    import_lines: Dict[str, int] = {}

    for decl in ast_obj.decls:
        try:
            if isinstance(
                decl, (ia.ExportDecl, ia.ImportDecl)
            ) and is_from_included_file(decl, abs_filepath):
                continue
            if isinstance(decl, ia.ExportDecl):
                line = _get_line(decl)
                for defn in decl.args:
                    atom = defn.args[0] if defn.args else None
                    name = _atom_to_name(atom) if atom else None
                    if name:
                        exports.append(name)
                        export_lines[name] = line

            elif isinstance(decl, ia.ImportDecl):
                line = _get_line(decl)
                for defn in decl.args:
                    atom = defn.args[0] if defn.args else None
                    name = _atom_to_name(atom) if atom else None
                    if name:
                        imports.append(name)
                        import_lines[name] = line
        except Exception:
            logger.warning(
                "Failed to extract export/import from %s in %s",
                type(decl).__name__,
                filepath,
                exc_info=True,
            )

    return ExportImportInfo(
        file=filepath,
        exports=exports,
        imports=imports,
        export_lines=export_lines,
        import_lines=import_lines,
    )


def _process_decl(
    decl: Any,
    container: _Container,
    read: _FileRead,
    scopes: Optional[DeclarationScopes] = None,
) -> None:
    """Process a single declaration, extracting requirements if applicable.

    The target keeps the names of every object around the declaration, which
    Ivy's parser leaves off inside a ``...`` continuation (*scopes*). In a
    module's body the parser names an action from the module, so the module's name
    is put before one it declares and before one of its parameters; any other
    target is looked up in the bodies around the module.
    """
    import ivy.ivy_ast as ia

    if not isinstance(decl, ia.ActionDecl):
        return

    defs = decl.defines()
    if not defs:
        return

    action_name = defs[0][0]

    # Determine if this is a mixin action
    m = MIXER_NAME_RE.match(action_name)
    if m:
        base_name = m.group(1)
        mixin_kind = m.group(2)  # "before", "after", "around", or "implement"
        # The mixer's own name serves only when no MixinDecl maps it: Ivy
        # writes it with the target's dots turned to underscores.
        monitor_action = container.mixin_map.get(action_name, base_name)
    else:
        mixin_kind = "direct"
        monitor_action = action_name
    if container.path:
        monitor_action = innermost_declared(
            monitor_action, container.path, container.declared, container.parameters
        )
    if scopes is not None:
        monitor_action = scopes.qualified_declaration(monitor_action, decl)

    # Get the action body
    body = _get_action_body(decl)
    if body is None:
        return

    # Walk the body
    _walk_body(body, read, _Place(monitor_action, mixin_kind))


def _get_action_body(decl: Any) -> Any:
    """Extract the body from an ActionDecl."""
    try:
        action_def = decl.args[0]  # ActionDef
        body = getattr(action_def, "body", None)
        if body is not None:
            return body
        # Some action defs store body in args
        if hasattr(action_def, "args") and len(action_def.args) > 0:
            return action_def.args[-1]
    except (IndexError, AttributeError):
        pass
    return None


def _statement_is_foreign(node: Any, abs_filepath: Optional[str]) -> bool:
    """Return True if *node*'s own location names a different file.

    Declarations that arrive through ``include`` (or through ``instance``
    module expansion) can lack a source location once merged into the
    compiled AST (measured on bgp: 405 of 1818 post-include ``ActionDecl``s
    carry no ``lineno.filename``, so the decl-level ``is_from_included_file``
    pre-filter cannot see they are foreign) -- but the requirement
    *statement* itself always carries its own ``lineno.filename``: under
    ``include`` that is the textual file it was written in, under
    ``instance`` it is the instantiation site. Either way it is present and
    trustworthy, which is what this authoritative, statement-level check
    relies on.
    """
    if abs_filepath is None:
        return False
    lineno = getattr(node, "lineno", None)
    node_filename = getattr(lineno, "filename", None) if lineno is not None else None
    if not node_filename:
        return False
    try:
        return os.path.abspath(node_filename) != abs_filepath
    except (TypeError, ValueError):
        return False


def _is_written_here(node: Any, abs_filepath: Optional[str]) -> bool:
    """Return True if the statement *node* stands in this file's own text.

    A statement an ``instance`` line expanded is located at that line, with a
    ``reference`` to where the module's body has it; the file and the line that
    hold it are the module's.
    """
    if _statement_is_foreign(node, abs_filepath):
        return False
    return getattr(getattr(node, "lineno", None), "reference", None) is None


def _requirement_kind(node: Any) -> Optional[str]:
    """Name the requirement statement *node* is, or None for any other node."""
    import ivy.ivy_actions as iact

    if isinstance(node, iact.RequiresAction):
        return "require"
    if isinstance(node, iact.EnsuresAction):
        return "ensure"
    if isinstance(node, iact.AssumeAction):
        return "assume"
    if isinstance(node, iact.AssertAction):
        return "assert"
    return None


def _walk_body(node: Any, read: _FileRead, place: _Place) -> None:
    """Recursively walk an action body collecting requirements and writes."""
    if node is None:
        return

    try:
        import ivy.ivy_actions as iact
    except ImportError:
        logger.debug("ivy.ivy_actions not available for body walking")
        return

    def walk(child: Any, at: _Place = place) -> None:
        _walk_body(child, read, at)

    # Requirement statements
    kind = _requirement_kind(node)
    if kind is not None:
        if _is_written_here(node, read.abs_filepath):
            _add_requirement(node, kind, read, place)
        return

    # Assignment: a write, of state or of a local
    if isinstance(node, (iact.AssignAction, iact.HavocAction)):
        _add_writes(node, node.args[:1], read, place)
        # Don't return — assignment may not have sub-actions but be safe
        return

    # Compound: Sequence, IfAction, WhileAction, LocalAction
    if isinstance(node, iact.Sequence):
        for arg in node.args:
            walk(arg)
        return

    if isinstance(node, iact.IfAction):
        # args[0] = condition, args[1] = then branch, args[2]? = else
        test = node.args[0]
        for kind, arg in zip(("if", "else"), node.args[1:]):
            walk(arg, place.inside(kind, test))
        return

    if isinstance(node, iact.ChoiceAction):
        # ``if * { … } else { … }``: args = the two branches
        for kind, arg in zip(("if", "else"), node.args):
            walk(arg, place.inside(kind, None))
        return

    if isinstance(node, iact.WhileAction):
        # args[0] = condition, args[1] = body; then the invariants, which Ivy
        # makes assertions of though none is written as one, and the ranking.
        walk(node.args[1], place.inside("while", node.args[0]))
        return

    if isinstance(node, iact.LocalAction):
        # args[:-1] = local vars, args[-1] = body
        if node.args:
            walk(node.args[-1])
        return

    # CallAction: args[0] = the callee and its arguments, args[1:] = what takes the
    # values it returns, each of them assigned
    if isinstance(node, iact.CallAction):
        _add_writes(node, node.args[1:], read, place)
        return

    # Generic: try to walk args for any other compound type
    for arg in getattr(node, "args", ()):
        if hasattr(arg, "args"):
            walk(arg)


def _add_requirement(
    node: Any,
    kind: str,
    read: _FileRead,
    place: _Place,
) -> None:
    """Create a RequirementNode from an AST node and add to the list."""
    line = _get_line(node)
    start_col = 0
    end_col = 0
    formula_text = _formula_to_text(node)
    antecedent = demand_of(antecedent_of_tree(node.args[0] if node.args else None))
    # End column defaults to end-of-line so that a populated `start_col` plus the
    # default `end_col=0` does not produce an inverted range. Source-line
    # length is the safest upper bound when the AST does not carry one.
    if 0 <= line < len(read.source_lines):
        end_col = len(read.source_lines[line])
    bracket_tags = _extract_bracket_tags(read.source_lines, line)
    from ivy_lsp.core.semantic.rfc_annotations import is_trivial_formula

    read.requirements.append(
        RequirementNode(
            id="",
            kind=kind,
            formula_text=formula_text,
            line=line,
            start_col=start_col,
            file=read.filepath,
            monitor_action=place.monitor_action,
            mixin_kind=place.mixin_kind,
            bracket_tags=bracket_tags,
            extraction_tier="ast",
            end_col=end_col,
            conditions=list(place.conditions),
            generating_sense=demanded_sense([*place.demands, antecedent]),
            trivial=is_trivial_formula(kind, formula_text),
        )
    )


def _add_writes(
    node: Any, targets: Sequence[Any], read: _FileRead, place: _Place
) -> None:
    """Record what *node* assigns, by the action whose body *place* is in."""
    if _statement_is_foreign(node, read.abs_filepath):
        return
    for target in targets:
        name = getattr(target, "relname", None) or getattr(target, "rep", None)
        if name:
            read.writes.append(
                StateWrite(name, read.filepath, _get_line(node), place.monitor_action)
            )


def _get_line(node: Any) -> int:
    """Get 0-based line number from an AST node."""
    lineno = getattr(node, "lineno", None)
    if lineno is not None:
        line = getattr(lineno, "line", None)
        if isinstance(line, int) and line > 0:
            return line - 1
    return 0


# The Ivy parser attaches a process-global, monotonically increasing label
# ("[asrt1]", "[asrt2]", ...) to every unlabelled require/assert/assume/ensure
# and `while` invariant -- see ivy_parser.py's `label_counter` /
# `newlabel('asrt')` / `addlabel`.
# Inside an object the label is qualified by the object's path
# ("[frame.asrt4618]", and "[vector[tls.extension].spec.asrt12]" in an instance
# of a parameterised module).
# In an Instance with parameters (`instance foo(X:s) : md(X)`), and in an
# object or an isolate with parameters (`object ob(x:s)`), the label also
# carries them: "[foo.asrt2(X:s)]", "[ob.asrt62(V0:s)]". The counter's part
# (`asrt` and digits) is read from the last dotted part of the label's name
# (`relname`, "foo.asrt2"), which holds no parameter list.
# `LabeledFormula.__str__` renders it as a literal prefix, so without leaving
# it out here, by printing the inner formula, formula_text would depend on how
# many formulas this process has already parsed rather than on the source file
# alone. Only that counter label goes: a label the user wrote (`require
# [my_check] ...`, which the parser qualifies the same way) stays. A label
# spelled like the counter's (`require [asrt7] ...`) reads as the counter's.
_COUNTER_LABEL_PART_RE = re.compile(r"asrt\d+")


def _has_counter_label(formula: Any) -> bool:
    """Return True if *formula*'s label reads as the parser's counter label."""
    name = getattr(getattr(formula, "label", None), "relname", None)
    if not isinstance(name, str):
        return False
    return _COUNTER_LABEL_PART_RE.fullmatch(name.rpartition(".")[2]) is not None


def _formula_to_text(node: Any) -> str:
    """Convert a requirement node's formula to text."""
    if not node.args:
        return str(node)
    return _text_of(node.args[0])


def _text_of(formula: Any) -> str:
    """Convert a formula, a requirement's or a test, to text."""
    try:
        if _has_counter_label(formula):
            return str(formula.formula)
        return str(formula)
    except Exception:
        # The whole formula, label included: a labelled formula's repr is its
        # str, so one that does not print raises here rather than store a text.
        return repr(formula)


def _extract_bracket_tags(source_lines: List[str], line: int) -> List[str]:
    """Parse bracket annotations from comment suffix.

    Delegates to rfc_annotations.parse_rfc_tags for the actual parsing.
    """
    if line >= len(source_lines):
        return []
    from ivy_lsp.core.semantic.rfc_annotations import parse_rfc_tags

    return parse_rfc_tags(source_lines[line])


def _build_mixin_map(ast_obj: Any, filepath: Optional[str] = None) -> Dict[str, str]:
    """Map mangled mixer names to mixee (monitored action) names.

    Scans ``MixinDecl`` entries in ``ast.decls``.  Each ``MixinDecl``
    contains a ``MixinBeforeDef``, ``MixinAfterDef`` or
    ``MixinImplementDef`` linking the mixer action to the mixee action.
    Ivy's ``mixer()`` and ``mixee()`` are methods; ``mixee()`` is the
    target's fully qualified declared name, resolved as Ivy resolves it.

    Declarations originating from included files are skipped so that
    mixin mappings from library files do not leak into the test file's
    requirement graph.
    """
    import ivy.ivy_ast as ia

    abs_filepath = os.path.abspath(filepath) if filepath else None
    mixin_map: Dict[str, str] = {}

    for decl in ast_obj.decls:
        if not isinstance(decl, ia.MixinDecl):
            continue
        if is_from_included_file(decl, abs_filepath):
            continue

        try:
            mixin_def = decl.args[0]
            mixer_name = mixin_def.mixer()
            mixee_name = mixin_def.mixee()

            if mixer_name and mixee_name:
                mixin_map[mixer_name] = mixee_name
        except Exception:
            logger.warning(
                "Failed to extract mixin mapping from %s",
                type(decl).__name__,
                exc_info=True,
            )

    return mixin_map


def _atom_to_name(atom: Any) -> Optional[str]:
    """Extract a name string from an Atom-like AST node."""
    if atom is None:
        return None
    relname = getattr(atom, "relname", None)
    if relname:
        return relname
    rep = getattr(atom, "rep", None)
    if rep:
        return rep
    return str(atom) if atom else None
