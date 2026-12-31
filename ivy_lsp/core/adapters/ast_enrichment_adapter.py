"""AST enrichment adapter for Tier 2 type information extraction.

Walks declarations in a parsed Ivy AST to extract type annotations:
sort names, enum variants, and an action's formal parameters and returns,
each as ``name:sort``. Requires ``ivy`` to be installed; degrades gracefully if
unavailable.
"""

from __future__ import annotations

import os
from typing import Any, List, Optional

from ivy_lsp.core.adapters.protocols import TypeAnnotation
from ivy_lsp.core.parsing.ast_to_symbols import (
    _ActionDeclarationLines,
    _declaration_line,
    _first_local_location,
    is_from_included_file,
)
from ivy_lsp.core.parsing.object_scopes import DeclarationScopes
from ivy_lsp.infra.observability import get_logger
from ivy_lsp.infra.utils.name_utils import get_last_component

logger = get_logger(__name__)


class AstEnrichmentAdapter:
    """Extracts type annotations from a parsed Ivy AST.

    Walks declarations to extract sort names, enum variants, modules' names, and
    an action's formal parameters and returns, each as ``name:sort``.

    Implements :class:`~ivy_lsp.core.adapters.protocols.IAstEnrichmentAdapter`.
    """

    def extract_type_info(
        self, ast: Any, filename: str, source: str
    ) -> List[TypeAnnotation]:
        """Walk *ast*.decls and return a :class:`TypeAnnotation` per declaration.

        Returns an empty list when *ast* is ``None`` or has no ``decls``.
        An action and a module keep the names of every object around them, which
        Ivy's parser leaves off inside a ``...`` continuation. An action declared
        with an ``action`` keyword in the file gets that keyword's line, where Ivy's
        parser gives one of the body if there is one; the action of a
        ``before``, ``after``, ``around`` or ``implement`` gets that block's.
        What an instance makes keeps the line of its ``instance``.
        Individual declaration failures are logged at WARNING and skipped.
        """
        if ast is None or not hasattr(ast, "decls"):
            return []

        annotations: List[TypeAnnotation] = []
        abs_filename = os.path.abspath(filename) if filename else filename
        scopes = DeclarationScopes(source, filename)
        declaration_lines = _ActionDeclarationLines(source, filename)
        for decl in ast.decls:
            try:
                if is_from_included_file(decl, abs_filename):
                    continue
                self._process_decl(
                    decl, filename, annotations, scopes, declaration_lines
                )
            except Exception:
                logger.warning(
                    "Failed to extract type info from %s",
                    type(decl).__name__,
                    exc_info=True,
                )
        return annotations

    # ------------------------------------------------------------------
    # Dispatch
    # ------------------------------------------------------------------

    def _process_decl(
        self,
        decl: Any,
        filename: str,
        annotations: List[TypeAnnotation],
        scopes: Optional[DeclarationScopes] = None,
        declaration_lines: Optional[_ActionDeclarationLines] = None,
    ) -> None:
        """Dispatch *decl* to the appropriate extractor."""
        try:
            import ivy.ivy_ast as ia
        except ImportError:
            # ivy is unavailable -- nothing to extract.
            return

        if isinstance(decl, ia.TypeDecl):
            self._extract_type_decl(decl, filename, annotations)
            return

        if isinstance(decl, ia.ActionDecl):
            self._extract_action_decl(
                decl, filename, annotations, scopes, declaration_lines
            )
            return

        if isinstance(decl, ia.ModuleDecl):
            self._extract_module_decl(decl, filename, annotations, scopes)
            return

    # ------------------------------------------------------------------
    # ModuleDecl extractor
    # ------------------------------------------------------------------

    def _extract_module_decl(
        self,
        decl: Any,
        filename: str,
        annotations: List[TypeAnnotation],
        scopes: Optional[DeclarationScopes] = None,
    ) -> None:
        """Extract a module's name; its body's declarations get no annotation."""
        defs = decl.defines()
        if not defs:
            return
        name, location = defs[0][:2]
        if location is None:
            # The Ivy on PyPI locates only the name in a module's definition.
            location = _first_local_location(decl, os.path.abspath(filename))
        if getattr(location, "reference", None) is not None:
            # A module of a module's body, which an ``instance`` line expanded.
            return
        if scopes is not None:
            name = scopes.qualified_declaration(name, decl)
        annotations.append(
            TypeAnnotation(
                name=get_last_component(name),
                qualified_name=name,
                sort_name="module",
                file=filename,
                line=_extract_line(decl, location, filename),
            )
        )

    # ------------------------------------------------------------------
    # TypeDecl extractor
    # ------------------------------------------------------------------

    def _extract_type_decl(
        self,
        decl: Any,
        filename: str,
        annotations: List[TypeAnnotation],
    ) -> None:
        """Extract sort name and optional enum variants from a TypeDecl."""
        defs = decl.defines()
        if not defs:
            return

        name = defs[0][0] if isinstance(defs[0], tuple) else str(defs[0])

        variants: List[str] = []
        is_enum = False
        sort_name = name

        # TypeDecl.args[0] may be a TypeDef whose second arg is an
        # EnumeratedSort listing variant names.
        if hasattr(decl, "args") and decl.args:
            sort_def = decl.args[0]
            if hasattr(sort_def, "extension") and sort_def.extension:
                is_enum = True
                for ext in sort_def.extension:
                    ext_name = getattr(ext, "rep", None) or str(ext)
                    variants.append(ext_name)

        location = defs[0][1] if isinstance(defs[0], tuple) else None
        line = _extract_line(decl, location, filename)
        short_name = get_last_component(name)

        annotations.append(
            TypeAnnotation(
                name=short_name,
                qualified_name=name,
                sort_name=sort_name,
                is_enum=is_enum,
                variants=variants,
                file=filename,
                line=line,
            )
        )

    # ------------------------------------------------------------------
    # ActionDecl extractor
    # ------------------------------------------------------------------

    def _extract_action_decl(
        self,
        decl: Any,
        filename: str,
        annotations: List[TypeAnnotation],
        scopes: Optional[DeclarationScopes] = None,
        declaration_lines: Optional[_ActionDeclarationLines] = None,
    ) -> None:
        """Extract an action's formal parameters and returns from an ActionDecl.

        Each formal is written ``name:sort`` (its name alone when it has no
        sort), without the ``fml:`` prefix Ivy's parser gives a formal's name,
        as the row reader drops it (``ast_to_symbols._extract_action_detail``).
        ``return_sort`` holds every formal return so, joined by ``", "``: the
        text the converter keeps from a row's ``returns (…)``.
        The line is the keyword's, where the converter finds one
        (``_declaration_line``), else Ivy's (:func:`_extract_line`).
        """
        defs = decl.defines()
        if not defs:
            return

        name = defs[0][0] if isinstance(defs[0], tuple) else str(defs[0])
        if scopes is not None:
            name = scopes.qualified_declaration(name, decl)

        params: List[str] = []
        return_sort = None

        def formal_text(formal: Any) -> str:
            f_name = (
                getattr(formal, "rep", None)
                or getattr(formal, "relname", None)
                or str(formal)
            )
            f_name = str(f_name).replace("fml:", "")
            f_sort = getattr(formal, "sort", None)
            return f"{f_name}:{f_sort}" if f_sort else f_name

        try:
            action_def = decl.args[0]
            params = [formal_text(p) for p in getattr(action_def, "formal_params", [])]
            formal_returns = getattr(action_def, "formal_returns", [])
            if formal_returns:
                return_sort = ", ".join(formal_text(r) for r in formal_returns)
        except (IndexError, AttributeError):
            logger.debug("Failed to extract action params for %s", name, exc_info=True)

        short_name = get_last_component(name)
        location = defs[0][1] if isinstance(defs[0], tuple) else None
        keyword_line = None
        if declaration_lines is not None:
            keyword_line = _declaration_line(
                decl, location, name, short_name, declaration_lines
            )
        line = (
            _extract_line(decl, location, filename)
            if keyword_line is None
            else keyword_line - 1
        )

        annotations.append(
            TypeAnnotation(
                name=short_name,
                qualified_name=name,
                sort_name="action",
                arity=len(params),
                params=params,
                return_sort=return_sort,
                file=filename,
                line=line,
            )
        )


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------


def _extract_line(decl: Any, location: Any = None, filename: str = "") -> int:
    """Return the 0-based line Ivy's parse gives *decl*, or 0 if it gives none.

    Ivy locates a type and a module at the name they define, and the action it
    makes from a ``before``, ``after``, ``around`` or ``implement`` only inside its
    body, where the first location is the block's own line.

    Args:
        decl: One of Ivy's declarations.
        location: The location ``defines()`` gives its name, if any.
        filename: The file being read; without one no body is searched.

    Returns:
        The line of the first of *location*, the declaration's own location and
        the first one of *filename* inside it that has one. The file's first line
        gives 0 as well, so no caller can tell it from a missing one.
    """
    line = getattr(location, "line", None)
    if not line:
        line = getattr(getattr(decl, "lineno", None), "line", None)
    if not line and filename:
        inside = _first_local_location(decl, os.path.abspath(filename))
        line = getattr(inside, "line", None)
    return line - 1 if line else 0
