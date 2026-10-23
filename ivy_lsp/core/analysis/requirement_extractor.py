"""Full-mode requirement extraction from Ivy AST bodies.

Walks ``ActionDecl`` bodies in the parsed AST to find ``RequiresAction``,
``EnsuresAction``, ``AssumeAction``, ``AssertAction`` and ``AssignAction``
nodes.  Cross-references ``MixinDecl`` entries to resolve which action
each monitor is attached to.
"""

from __future__ import annotations

import logging
import os
import re
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from ivy_lsp.core.analysis.requirement_graph import RequirementNode
from ivy_lsp.core.parsing.ast_to_symbols import is_from_included_file

if TYPE_CHECKING:
    from ivy_lsp.core.analysis.test_scope import ExportImportInfo

logger = logging.getLogger(__name__)

# Pattern to detect mangled mixin action names: "foo[before1]", "bar[after2]",
# "baz[around1]", "qux[implement0]"
#
# ivy-pattern-exempt: out of charter (ticket 02 D12). This parses an *internal
# key format* this module mints itself, not Ivy source — `before` here is a
# substring of a generated identifier, never a declaration keyword in a file.
# Do not "fix" this format to drop `implement`: full-mode extraction reads
# requirements out of `implement` blocks, and 12 requirement lines live in 5 of
# them, so narrowing the key would delete the AST path's own extraction.
_MIXIN_NAME_RE = re.compile(r"^([^[]+)\[(before|after|around|implement)(\d+)\]$")


def extract_requirements_full(
    ast_obj: Any,
    filepath: str,
    source: str,
) -> Tuple[List[RequirementNode], List[Tuple[str, str, int]]]:
    """Extract all requirements from AST using full parser.

    Returns:
        A tuple of (requirements, writes) where writes are
        ``(var_name, filepath, line)`` triples for assignments.
    """
    if ast_obj is None or not hasattr(ast_obj, "decls"):
        return [], []

    abs_filepath = os.path.abspath(filepath) if filepath else None
    mixin_map = _build_mixin_map(ast_obj, filepath)
    source_lines = source.split("\n")
    requirements: List[RequirementNode] = []
    writes: List[Tuple[str, str, int]] = []

    for decl in ast_obj.decls:
        if is_from_included_file(decl, abs_filepath):
            continue
        try:
            _process_decl(
                decl,
                filepath,
                abs_filepath,
                source_lines,
                mixin_map,
                requirements,
                writes,
            )
        except Exception:
            logger.warning(
                "Failed to extract requirements from %s in %s",
                type(decl).__name__,
                filepath,
                exc_info=True,
            )

    return requirements, writes


def extract_requirements(
    source: str,
    filepath: str,
    *,
    ast: Any = None,
) -> Tuple[List[RequirementNode], List[Tuple[str, str, int]]]:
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
    filepath: str,
    abs_filepath: Optional[str],
    source_lines: List[str],
    mixin_map: Dict[str, str],
    requirements: List[RequirementNode],
    writes: List[Tuple[str, str, int]],
) -> None:
    """Process a single declaration, extracting requirements if applicable."""
    import ivy.ivy_ast as ia

    if not isinstance(decl, ia.ActionDecl):
        return

    defs = decl.defines()
    if not defs:
        return

    action_name = defs[0][0]

    # Determine if this is a mixin action
    m = _MIXIN_NAME_RE.match(action_name)
    if m:
        base_name = m.group(1)
        mixin_kind = m.group(2)  # "before", "after", "around", or "implement"
        monitor_action = mixin_map.get(action_name, base_name)
    else:
        mixin_kind = "direct"
        monitor_action = action_name

    # Get the action body
    body = _get_action_body(decl)
    if body is None:
        return

    # Walk the body
    _walk_body(
        body,
        filepath,
        abs_filepath,
        source_lines,
        monitor_action,
        mixin_kind,
        requirements,
        writes,
    )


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


def _walk_body(
    node: Any,
    filepath: str,
    abs_filepath: Optional[str],
    source_lines: List[str],
    monitor_action: str,
    mixin_kind: str,
    requirements: List[RequirementNode],
    writes: List[Tuple[str, str, int]],
) -> None:
    """Recursively walk an action body collecting requirements and writes."""
    if node is None:
        return

    try:
        import ivy.ivy_actions as iact
    except ImportError:
        logger.debug("ivy.ivy_actions not available for body walking")
        return

    # Requirement statements
    if isinstance(node, iact.RequiresAction):
        if not _statement_is_foreign(node, abs_filepath):
            _add_requirement(
                node,
                "require",
                filepath,
                source_lines,
                monitor_action,
                mixin_kind,
                requirements,
            )
        return

    if isinstance(node, iact.EnsuresAction):
        if not _statement_is_foreign(node, abs_filepath):
            _add_requirement(
                node,
                "ensure",
                filepath,
                source_lines,
                monitor_action,
                mixin_kind,
                requirements,
            )
        return

    if isinstance(node, iact.AssumeAction):
        if not _statement_is_foreign(node, abs_filepath):
            _add_requirement(
                node,
                "assume",
                filepath,
                source_lines,
                monitor_action,
                mixin_kind,
                requirements,
            )
        return

    if isinstance(node, iact.AssertAction):
        if not _statement_is_foreign(node, abs_filepath):
            _add_requirement(
                node,
                "assert",
                filepath,
                source_lines,
                monitor_action,
                mixin_kind,
                requirements,
            )
        return

    # Assignment: track state variable writes
    if isinstance(node, iact.AssignAction):
        if not _statement_is_foreign(node, abs_filepath):
            _add_write(node, filepath, writes)
        # Don't return — assignment may not have sub-actions but be safe
        return

    # Compound: Sequence, IfAction, WhileAction, LocalAction
    if isinstance(node, iact.Sequence):
        for arg in node.args:
            _walk_body(
                arg,
                filepath,
                abs_filepath,
                source_lines,
                monitor_action,
                mixin_kind,
                requirements,
                writes,
            )
        return

    if isinstance(node, iact.IfAction):
        # args[0] = condition, args[1] = then branch, args[2]? = else
        for arg in node.args[1:]:
            _walk_body(
                arg,
                filepath,
                abs_filepath,
                source_lines,
                monitor_action,
                mixin_kind,
                requirements,
                writes,
            )
        return

    if isinstance(node, iact.LocalAction):
        # args[:-1] = local vars, args[-1] = body
        if node.args:
            _walk_body(
                node.args[-1],
                filepath,
                abs_filepath,
                source_lines,
                monitor_action,
                mixin_kind,
                requirements,
                writes,
            )
        return

    # CallAction: walk into callee's body if inline
    if isinstance(node, iact.CallAction):
        return

    # Generic: try to walk args for any other compound type
    for arg in getattr(node, "args", ()):
        if hasattr(arg, "args"):
            _walk_body(
                arg,
                filepath,
                abs_filepath,
                source_lines,
                monitor_action,
                mixin_kind,
                requirements,
                writes,
            )


def _add_requirement(
    node: Any,
    kind: str,
    filepath: str,
    source_lines: List[str],
    monitor_action: str,
    mixin_kind: str,
    requirements: List[RequirementNode],
) -> None:
    """Create a RequirementNode from an AST node and add to the list."""
    line = _get_line(node)
    col = 0
    end_col = 0
    formula_text = _formula_to_text(node)
    # End column defaults to end-of-line so that a populated `col` plus the
    # default `end_col=0` does not produce an inverted range. Source-line
    # length is the safest upper bound when the AST does not carry one.
    if 0 <= line < len(source_lines):
        end_col = len(source_lines[line])
    bracket_tags = _extract_bracket_tags(source_lines, line)

    req_id = f"{filepath}:{line}"
    requirements.append(
        RequirementNode(
            id=req_id,
            kind=kind,
            formula_text=formula_text,
            line=line,
            col=col,
            file=filepath,
            monitor_action=monitor_action,
            mixin_kind=mixin_kind,
            bracket_tags=bracket_tags,
            extraction_tier="ast",
            end_col=end_col,
        )
    )


def _add_write(
    node: Any,
    filepath: str,
    writes: List[Tuple[str, str, int]],
) -> None:
    """Record an assignment target as a state variable write."""
    if not node.args:
        return
    lhs = node.args[0]
    var_name = getattr(lhs, "relname", None) or getattr(lhs, "rep", None)
    if var_name:
        line = _get_line(node)
        writes.append((var_name, filepath, line))


def _get_line(node: Any) -> int:
    """Get 0-based line number from an AST node."""
    lineno = getattr(node, "lineno", None)
    if lineno is not None:
        line = getattr(lineno, "line", None)
        if isinstance(line, int) and line > 0:
            return line - 1
    return 0


# The Ivy parser attaches a process-global, monotonically increasing label
# ("[asrt1]", "[asrt2]", ...) to every unlabelled require/assert/ensure --
# see ivy_parser.py's `label_counter` / `newlabel('asrt')` / `addlabel`.
# `LabeledFormula.__str__` renders it as a literal prefix, so without
# stripping it here formula_text would depend on how many formulas this
# process has already parsed rather than on the source file alone.
_ASRT_LABEL_RE = re.compile(r"^\[asrt\d+\]\s*")


def _formula_to_text(node: Any) -> str:
    """Convert a requirement node's formula to text."""
    if not node.args:
        return _ASRT_LABEL_RE.sub("", str(node))
    formula = node.args[0]
    try:
        return _ASRT_LABEL_RE.sub("", str(formula))
    except Exception:
        return _ASRT_LABEL_RE.sub("", repr(formula))


def _extract_bracket_tags(source_lines: List[str], line: int) -> List[str]:
    """Parse bracket annotations from comment suffix.

    Delegates to rfc_annotations.parse_rfc_tags for the actual parsing.
    """
    if line < 0 or line >= len(source_lines):
        return []
    from ivy_lsp.core.semantic.rfc_annotations import parse_rfc_tags

    return parse_rfc_tags(source_lines[line])


def _build_mixin_map(ast_obj: Any, filepath: Optional[str] = None) -> Dict[str, str]:
    """Map mangled mixer names to mixee (monitored action) names.

    Scans ``MixinDecl`` entries in ``ast.decls``.  Each ``MixinDecl``
    contains a ``MixinBeforeDef`` or ``MixinAfterDef`` linking the
    mixer action to the mixee action.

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
            mixin_def = decl.args[0]  # MixinBeforeDef or MixinAfterDef
            mixer = getattr(mixin_def, "mixer", None)
            mixee = getattr(mixin_def, "mixee", None)

            if mixer is None or mixee is None:
                # Try args: args[0] = mixer, args[1] = mixee
                if hasattr(mixin_def, "args") and len(mixin_def.args) >= 2:
                    mixer = mixin_def.args[0]
                    mixee = mixin_def.args[1]

            mixer_name = _atom_to_name(mixer)
            mixee_name = _atom_to_name(mixee)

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
