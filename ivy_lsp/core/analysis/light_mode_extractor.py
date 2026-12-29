"""Requirement extraction for light mode (no Z3/full parser).

Dispatches to the lexer-based extractor when the PLY lexer is available,
falling back to regex-based extraction otherwise.

The fallback reads requirements and assignments from tokens too, made by a
regular expression (``tokenize_by_pattern``), so both light tiers give a
statement one row. Its cascade is separate from the symbol extraction cascade in
ivy_lsp.core.parsing.tiered_extractor.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from ivy_lsp.core.analysis.requirement_graph import RequirementNode, StateWrite
from ivy_lsp.core.parsing.token_stream import tokenize_by_pattern
from ivy_lsp.core.patterns import EXPORT_RE, IMPORT_RE
from ivy_lsp.infra.observability import get_logger

if TYPE_CHECKING:
    from ivy_lsp.core.analysis.test_scope import ExportImportInfo

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Lexer availability check
# ---------------------------------------------------------------------------

_LEXER_AVAILABLE: bool = False


def _check_lexer() -> bool:
    """Check whether Ivy's PLY lexer is importable, and cache that it is.

    A miss is not cached: the next call looks again.
    """
    global _LEXER_AVAILABLE
    if _LEXER_AVAILABLE:
        return True
    try:
        # Ivy's own module: `token_stream` imports it only when it tokenizes, so
        # importing `token_stream` succeeds without Ivy.
        import ivy.ivy_lexer  # noqa: F401

        _LEXER_AVAILABLE = True
    except ImportError:
        _LEXER_AVAILABLE = False
    return _LEXER_AVAILABLE


# ---------------------------------------------------------------------------
# Regex patterns (used by fallback path)
# ---------------------------------------------------------------------------

# Declaration patterns come from `ivy_lsp.core.patterns` (imported above).
#
# The export/import patterns used to be written here as `(?:action\s+)?export`,
# putting the optional group BEFORE the keyword. That is not Ivy syntax, and on
# the normal `export action foo` spelling group 1 captured the literal string
# "action" instead of the action name. Canonical EXPORT_RE / IMPORT_RE put the
# optional part after the keyword, where it belongs.

# ---------------------------------------------------------------------------
# Public API (dispatch)
# ---------------------------------------------------------------------------


def extract_requirements_light(
    source: str,
    filepath: str,
    token_stream: Optional[Any] = None,
) -> Tuple[List[RequirementNode], List[StateWrite]]:
    """Dispatch to lexer or regex extraction.

    When the PLY lexer is available, delegates to
    ``lexer_requirement_extractor.extract_requirements_lexer`` for
    higher fidelity.  Falls back to regex-based extraction if the
    lexer is unavailable or encounters errors (e.g. native blocks
    with C++ string literals containing ``>>>``).
    """
    if _check_lexer():
        from ivy_lsp.core.analysis.lexer_requirement_extractor import (
            extract_requirements_lexer,
        )

        # If caller provided a token_stream with errors, skip lexer path.
        if token_stream is not None and token_stream.error_info is not None:
            return _extract_requirements_regex(source, filepath)

        # Try lexer; on tokenization error, fall back to regex.
        from ivy_lsp.core.parsing.token_stream import tokenize_ivy

        if token_stream is None:
            token_stream = tokenize_ivy(source, filepath)

        if token_stream.error_info is not None:
            logger.debug(
                "Lexer had errors for %s; falling back to regex extraction",
                filepath,
            )
            return _extract_requirements_regex(source, filepath)

        return extract_requirements_lexer(source, filepath, token_stream=token_stream)
    return _extract_requirements_regex(source, filepath)


def extract_exports_imports_light(
    source: str,
    filepath: str,
    token_stream: Optional[Any] = None,
) -> "ExportImportInfo":
    """Dispatch to lexer or regex export/import extraction."""
    if _check_lexer():
        # Fall back to regex if token stream has errors.
        if token_stream is not None and token_stream.error_info is not None:
            return _extract_exports_imports_regex(source, filepath)

        from ivy_lsp.core.analysis.lexer_requirement_extractor import (
            extract_exports_imports_lexer,
        )

        return extract_exports_imports_lexer(
            source, filepath, token_stream=token_stream
        )
    return _extract_exports_imports_regex(source, filepath)


# ---------------------------------------------------------------------------
# Regex fallback: requirements
# ---------------------------------------------------------------------------


def _extract_requirements_regex(
    source: str,
    filepath: str,
) -> Tuple[List[RequirementNode], List[StateWrite]]:
    """Regex-based requirement extraction (fallback path)."""
    if not source:
        return [], []

    from ivy_lsp.core.analysis.lexer_requirement_extractor import (
        requirements_from_tokens,
    )

    stream = tokenize_by_pattern(source, filepath)
    return requirements_from_tokens(stream, filepath, "regex")


# ---------------------------------------------------------------------------
# Regex fallback: exports/imports
# ---------------------------------------------------------------------------


def _extract_exports_imports_regex(
    source: str,
    filepath: str,
) -> "ExportImportInfo":
    """Regex-based export/import extraction (fallback path)."""
    from ivy_lsp.core.analysis.test_scope import ExportImportInfo

    exports: List[str] = []
    imports: List[str] = []
    export_lines: Dict[str, int] = {}
    import_lines: Dict[str, int] = {}

    for m in EXPORT_RE.finditer(source):
        # Skip matches inside Ivy comments (# is the comment character).
        line_start = source.rfind("\n", 0, m.start()) + 1
        line_text = source[line_start : m.start()]
        if "#" in line_text:
            continue
        name = m.group(1)
        line = source[: m.start()].count("\n")
        exports.append(name)
        export_lines[name] = line

    for m in IMPORT_RE.finditer(source):
        line_start = source.rfind("\n", 0, m.start()) + 1
        line_text = source[line_start : m.start()]
        if "#" in line_text:
            continue
        name = m.group(1)
        line = source[: m.start()].count("\n")
        imports.append(name)
        import_lines[name] = line

    return ExportImportInfo(
        file=filepath,
        exports=exports,
        imports=imports,
        export_lines=export_lines,
        import_lines=import_lines,
    )
