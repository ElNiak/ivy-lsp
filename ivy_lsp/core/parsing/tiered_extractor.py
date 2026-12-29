"""Tiered symbol extraction: parser -> lexer -> regex cascade.

Provides a unified ``TieredExtractor`` that attempts the richest available
parsing strategy first, falling back to cheaper alternatives when the
preferred tier fails or is unavailable.

Tier 1 (parser): ``IvyParserWrapper`` + ``ast_to_symbols`` — full AST,
    requires Z3 / ivy package.
Tier 2 (lexer): ``fallback_scan`` — PLY token-based symbol extraction,
    requires PLY but not Z3.
Tier 3 (regex): Lightweight regex patterns — always available, least
    accurate (can match inside comments / native blocks).
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, List, Optional, Tuple

from lsprotocol.types import SymbolKind

from ivy_lsp.core.parsing.fallback_scanner import (
    LISTING_WORDS,
    listed_names,
    statement_body_spans,
)
from ivy_lsp.core.parsing.reference_extraction import extract_references_regex
from ivy_lsp.core.parsing.symbols import IvySymbol, SymbolReference
from ivy_lsp.core.parsing.token_stream import TokenStream, tokenize_by_pattern
from ivy_lsp.core.patterns import (
    ACTION_SIG_RE,
    CONTAINER_DECL_RE,
    DEFINABLE_BODY_RE,
    EXPORT_RE,
    FUNCTION_RE,
    IMPORT_RE,
    INCLUDE_RE,
    INDIVIDUAL_RE,
    PARAMETER_VAR_RE,
    RELATION_RE,
    TYPE_RE,
)
from ivy_lsp.infra.config import get_config
from ivy_lsp.infra.observability import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Result data types
# ---------------------------------------------------------------------------


@dataclass
class TierError:
    """Record of a failed tier attempt."""

    tier: int
    error_type: str  # e.g. "ImportError", "ParseError", "LexerError"
    message: str
    timing_ms: float
    # Set only for a parser-lock miss: who held the lock, and for how long.
    holder: Optional[str] = None
    held_s: Optional[float] = None


@dataclass
class ExtractionResult:
    """Result of tiered symbol extraction from a single Ivy file."""

    symbols: List[IvySymbol] = field(default_factory=list)
    includes: List[str] = field(default_factory=list)
    references: List[SymbolReference] = field(default_factory=list)
    tier_used: int = 0
    timing_ms: float = 0.0
    errors: List[TierError] = field(default_factory=list)
    ast: Any = None
    """The parsed Ivy AST, set only when Tier 1 (parser) succeeded."""
    parser_unavailable: bool = False
    """True when Tier 1 was not attempted for this file because the parser is
    unavailable to the extractor (its import failed, here or on an earlier
    file, or ``skip_tier1`` was set)."""

    @property
    def symbol_count(self) -> int:
        """Total symbols including nested children."""

        def _count(syms: List[IvySymbol]) -> int:
            total = 0
            for s in syms:
                total += 1
                total += _count(s.children)
            return total

        return _count(self.symbols)


# ---------------------------------------------------------------------------
# Tier 3: Regex patterns (relocated from mcp_server.py)
# ---------------------------------------------------------------------------

# Tier 3's declaration patterns come from `ivy_lsp.core.patterns` (imported
# above). Tier 3 is the only tier needing neither Z3 nor PLY, so it stays -- but
# its patterns are the canonical ones rather than a private second copy.
#
# One behaviour change came with the move: the include pattern used to anchor at
# column zero, so an indented `include` was invisible to it. Canonical
# INCLUDE_RE allows leading whitespace.

# ---------------------------------------------------------------------------
# Capability probe (shared with the MCP side)
# ---------------------------------------------------------------------------


# Each distinct reason the probe's import failed (``"<type>: <message>"``),
# kept so the process warns about it once rather than on every probe.
_TIER1_PROBE_FAILURES_WARNED: set[str] = set()


def tier1_available() -> bool:
    """Report whether Tier 1 (the real Ivy parser) is importable.

    Unlike :meth:`TieredExtractor.probe_tiers`, which checks the LSP's own
    ``ast_to_symbols``/``IvyParserWrapper`` wrapper modules, this checks the
    ``ivy`` package itself -- the capability those wrappers depend on. No
    caching: Python's own import cache already makes repeated calls cheap,
    and a cache here would fight ``monkeypatch`` in tests.

    Any exception from the import means unavailable, not only ``ImportError``:
    a broken Z3 install raises its own (``Z3Exception`` when libz3 cannot load)
    while ``ivy.ivy_parser`` imports it.  Each distinct failure is logged once,
    at WARNING with its type.

    Returns:
        ``True`` iff ``import ivy.ivy_parser`` succeeds.
    """
    try:
        import ivy.ivy_parser  # noqa: F401
    except Exception as exc:
        failure = f"{type(exc).__name__}: {exc}"
        if failure not in _TIER1_PROBE_FAILURES_WARNED:
            _TIER1_PROBE_FAILURES_WARNED.add(failure)
            logger.warning(
                "Tier 1 parser unavailable: import ivy.ivy_parser raised %s", failure
            )
        return False
    return True


def _is_wrapped_import_failure(exc: BaseException) -> bool:
    """Report whether *exc* is a ``RuntimeError`` raised over a failed import.

    ``IvyParserWrapper.parse`` re-raises a failed ``import ivy.ivy_parser`` (Z3
    missing) as ``RuntimeError('Z3 is required but not available...')`` chained
    to the ``ImportError``, so Tier 1 is as unavailable as after a bare
    ``ImportError``.  Implicit chaining (``__context__``) counts too.
    """
    return isinstance(exc, RuntimeError) and (
        isinstance(exc.__cause__, ImportError)
        or isinstance(exc.__context__, ImportError)
    )


# ---------------------------------------------------------------------------
# TieredExtractor
# ---------------------------------------------------------------------------


class TieredExtractor:
    """Cascading symbol extraction: Parser -> Lexer -> Regex.

    Each tier is attempted in order.  On failure (ImportError, parse error,
    lexer error), the next tier is tried.  ImportErrors are cached per
    instance so repeated import attempts are avoided; for Tier 1 that
    includes the ``RuntimeError`` the parser session wraps a failed
    ``import ivy.ivy_parser`` in, and any other exception that import raises
    (a broken Z3 install), as :func:`tier1_available` confirms.

    Parameters
    ----------
    resolve_callback:
        Optional include-resolution callback for the parser tier.
        Signature: ``(include_name: str, from_file: str) -> Optional[str]``.
    parser_timeout:
        Seconds to wait for the parser lock (Tier 1).  ``None`` waits the
        configured ``lock_timeout``.
    holder:
        Label the parser lock carries while this extractor's Tier 1 parse
        holds it.  ``None`` uses the current thread's name.
    """

    def __init__(
        self,
        resolve_callback: Optional[Callable[[str, str], Optional[str]]] = None,
        parser_timeout: Optional[float] = None,
        skip_tier1: bool = False,
        stdlib_resolve_callback: Optional[Callable[[str], Optional[str]]] = None,
        holder: Optional[str] = None,
    ) -> None:
        """Initialize with optional resolve callbacks and parser timeout.

        Args:
            resolve_callback: Resolve include names to file paths.
            parser_timeout: Seconds to wait for the parser lock (Tier 1).
                ``None`` waits the configured ``lock_timeout``.
            skip_tier1: If ``True``, disable Tier 1 (AST parser) entirely.
                The ``force_tier`` setting then has no effect here.
            stdlib_resolve_callback: Resolve a stdlib include name to a path,
                typically ``IncludeResolver.resolve_stdlib``. Without it the
                parser's fallback reads the installed ivy package's stdlib,
                which can differ from the workspace's.
            holder: Label stamped on the parser lock during a Tier 1 parse.
        """
        self._resolve_callback = resolve_callback
        self._stdlib_resolve_callback = stdlib_resolve_callback
        self._parser_timeout = parser_timeout
        self._holder = holder
        # Kept apart from _parser_available, which a missing parser also sets.
        self._skip_tier1 = skip_tier1
        # Cached import-availability flags (None = not checked yet)
        self._parser_available: Optional[bool] = False if skip_tier1 else None
        self._lexer_available: Optional[bool] = None

    # -- Public API ---------------------------------------------------------

    def probe_tiers(self) -> dict:
        """Test which parsing tiers are available without caching failures.

        Returns a dict with keys ``tier_1``, ``tier_2``, ``tier_3`` (always True)
        and ``best_available`` (int).
        """
        result: dict = {"tier_1": False, "tier_2": False, "tier_3": True}

        # Tier 1: try importing parser (same imports as _try_parser)
        try:
            from ivy_lsp.core.parsing.ast_to_symbols import ast_to_symbols  # noqa: F401
            from ivy_lsp.core.parsing.parser_session import (  # noqa: F401
                IvyParserWrapper,
            )

            result["tier_1"] = True
        except ImportError as exc:
            result["tier_1_error"] = str(exc)

        # Tier 2: try importing lexer (same imports as _try_lexer)
        try:
            from ivy_lsp.core.parsing.fallback_scanner import (  # noqa: F401
                fallback_scan,
            )

            result["tier_2"] = True
        except ImportError as exc:
            result["tier_2_error"] = str(exc)

        if result["tier_1"]:
            result["best_available"] = 1
        elif result["tier_2"]:
            result["best_available"] = 2
        else:
            result["best_available"] = 3

        return result

    def extract(
        self,
        source: str,
        filepath: str,
        *,
        force_tier: Optional[int] = None,
    ) -> ExtractionResult:
        """Extract symbols and includes from Ivy source using the best tier.

        Attempts Tier 1 (parser), then Tier 2 (lexer), then Tier 3 (regex).
        Returns an ``ExtractionResult`` with the symbols, includes, which
        tier succeeded, timing, and any errors from failed tiers.

        Args:
            source: The Ivy source code text to extract from.
            filepath: Path to the source file (used for cache keys and diagnostics).
            force_tier: The tier to start at: 1, 2 or 3, or 0 for the
                automatic cascade. A tier that fails is followed by the next
                one, whether or not it was forced. ``None`` takes the
                ``force_tier`` setting, except on an extractor built with
                ``skip_tier1``, which then cascades from Tier 2.

        Returns:
            What the first tier that succeeded read.
        """
        if not source or not source.strip():
            return ExtractionResult(tier_used=0, timing_ms=0.0)

        if force_tier is None:
            force_tier = 0 if self._skip_tier1 else get_config().force_tier

        errors: List[TierError] = []
        parser_unavailable = self._parser_available is False and force_tier in (0, 1)

        # -- Tier 1: Parser ------------------------------------------------
        if self._parser_available is not False and force_tier in (0, 1):
            t0 = time.monotonic()
            try:
                symbols, includes, references, ast_obj = self._try_parser(
                    source, filepath
                )
                elapsed = (time.monotonic() - t0) * 1000
                logger.debug(
                    "%s: tier=1 (parser) succeeded, %d symbols, %d includes (%.1fms)",
                    filepath,
                    _count_symbols(symbols),
                    len(includes),
                    elapsed,
                )
                result = ExtractionResult(
                    symbols=symbols,
                    includes=includes,
                    references=references,
                    tier_used=1,
                    timing_ms=elapsed,
                    errors=errors,
                    ast=ast_obj,
                )
                self._trace_result(filepath, result)
                return result
            except ImportError as exc:
                elapsed = (time.monotonic() - t0) * 1000
                self._parser_available = False
                parser_unavailable = True
                err = TierError(1, "ImportError", str(exc), elapsed)
                errors.append(err)
                logger.debug(
                    "%s: tier=1 failed (ImportError: %s) (%.1fms) — parser "
                    "unavailable, caching for this instance",
                    filepath,
                    exc,
                    elapsed,
                )
            except Exception as exc:
                elapsed = (time.monotonic() - t0) * 1000
                err = TierError(
                    1,
                    type(exc).__name__,
                    str(exc),
                    elapsed,
                    holder=getattr(exc, "holder", None),
                    held_s=getattr(exc, "held_s", None),
                )
                errors.append(err)
                # A broken Z3 install raises its own exception, unwrapped,
                # from the parser module's import; re-running that import
                # (the probe) tells it apart from a failure while parsing.
                if _is_wrapped_import_failure(exc) or not tier1_available():
                    self._parser_available = False
                    parser_unavailable = True
                    logger.warning(
                        "%s: tier=1 failed (%s: %s) (%.1fms) — parser module "
                        "not importable, caching for this instance",
                        filepath,
                        type(exc).__name__,
                        exc,
                        elapsed,
                    )
                else:
                    logger.warning(
                        "%s: tier=1 failed (%s: %s) (%.1fms)",
                        filepath,
                        type(exc).__name__,
                        exc,
                        elapsed,
                    )

        # -- Tier 2: Lexer -------------------------------------------------
        if self._lexer_available is not False and force_tier in (0, 1, 2):
            t0 = time.monotonic()
            try:
                symbols, includes, references = self._try_lexer(source, filepath)
                elapsed = (time.monotonic() - t0) * 1000
                logger.debug(
                    "%s: tier=2 (lexer) succeeded, %d symbols, %d includes (%.1fms)",
                    filepath,
                    _count_symbols(symbols),
                    len(includes),
                    elapsed,
                )
                result = ExtractionResult(
                    symbols=symbols,
                    includes=includes,
                    references=references,
                    tier_used=2,
                    timing_ms=elapsed,
                    errors=errors,
                    parser_unavailable=parser_unavailable,
                )
                self._trace_result(filepath, result)
                return result
            except ImportError as exc:
                elapsed = (time.monotonic() - t0) * 1000
                self._lexer_available = False
                err = TierError(2, "ImportError", str(exc), elapsed)
                errors.append(err)
                logger.debug(
                    "%s: tier=2 failed (ImportError: %s) (%.1fms) — lexer "
                    "unavailable, caching for this instance",
                    filepath,
                    exc,
                    elapsed,
                )
            except Exception as exc:
                elapsed = (time.monotonic() - t0) * 1000
                err = TierError(2, type(exc).__name__, str(exc), elapsed)
                errors.append(err)
                logger.warning(
                    "%s: tier=2 failed (%s: %s) (%.1fms)",
                    filepath,
                    type(exc).__name__,
                    exc,
                    elapsed,
                )

        # -- Tier 3: Regex --------------------------------------------------
        # It needs the ``ivy`` package (``panther_ms_ivy``, a hard dependency):
        # the references read Ivy's reserved words
        # (``token_stream.reserved_words()``).
        t0 = time.monotonic()
        symbols, includes, references = self._try_regex(source, filepath)
        elapsed = (time.monotonic() - t0) * 1000
        logger.debug(
            "%s: tier=3 (regex) succeeded, %d symbols, %d includes (%.1fms)",
            filepath,
            _count_symbols(symbols),
            len(includes),
            elapsed,
        )
        result = ExtractionResult(
            symbols=symbols,
            includes=includes,
            references=references,
            tier_used=3,
            timing_ms=elapsed,
            errors=errors,
            parser_unavailable=parser_unavailable,
        )
        self._trace_result(filepath, result)
        return result

    @staticmethod
    def _trace_result(filepath: str, result: ExtractionResult) -> None:
        """Send extraction result to the debug tracer (no-op when disabled)."""
        from ivy_lsp.infra.observability import get_tracer

        tracer = get_tracer()
        if tracer is not None:
            tracer.trace_tier_selection(filepath, result)

    # -- Tier implementations -----------------------------------------------

    def _try_parser(
        self, source: str, filepath: str
    ) -> Tuple[List[IvySymbol], List[str], List[SymbolReference], Any]:
        """Tier 1: Full PLY parser via IvyParserWrapper + ast_to_symbols.

        Raises ImportError if ivy package is unavailable.
        Raises RuntimeError if parsing fails.
        """
        from ivy_lsp.core.parsing.ast_to_symbols import (
            ast_to_symbols,
            extract_references_from_ast,
        )
        from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

        wrapper = IvyParserWrapper(
            resolve_callback=self._resolve_callback,
            stdlib_resolve_callback=self._stdlib_resolve_callback,
        )
        result = wrapper.parse(
            source,
            filename=filepath,
            timeout=self._parser_timeout,
            holder=self._holder,
        )

        if not result.success or result.ast is None:
            from ivy_lsp.infra.utils.ivy_output import format_ivy_errors

            formatted = format_ivy_errors(list(result.errors))
            raise RuntimeError(
                f"Parse failed with {len(result.errors)} error(s): {formatted}"
            )

        symbols = ast_to_symbols(result.ast, filepath, source)

        # Extract includes from AST declarations
        includes = _extract_includes_from_ast(result.ast)

        # Extract references from AST
        try:
            references = extract_references_from_ast(result.ast, filepath, source)
        except Exception:
            logger.warning(
                "AST reference extraction failed for %s", filepath, exc_info=True
            )
            references = []

        return symbols, includes, references, result.ast

    def _try_lexer(
        self, source: str, filepath: str
    ) -> Tuple[List[IvySymbol], List[str], List[SymbolReference]]:
        """Tier 2: PLY lexer via fallback_scan.

        Raises ImportError if PLY is unavailable.
        Raises RuntimeError if the lexer fails entirely.
        """
        from ivy_lsp.core.parsing.fallback_scanner import fallback_scan

        symbols, error_info = fallback_scan(source, filename=filepath)

        if not symbols and error_info is not None:
            raise RuntimeError(
                f"Lexer error at line {error_info.get('line', '?')}: "
                f"{error_info.get('message', 'unknown')}"
            )

        # Extract includes from the symbol list (fallback_scan emits
        # IvySymbol(kind=File, detail="include") for include directives)
        includes = [
            sym.name
            for sym in symbols
            if sym.kind == SymbolKind.File and sym.detail == "include"
        ]

        # Filter out the include symbols from the main symbol list
        # (they are metadata, not declarations)
        declaration_symbols = [
            sym
            for sym in symbols
            if not (sym.kind == SymbolKind.File and sym.detail == "include")
        ]

        # Extract references using shared regex helper
        references = extract_references_regex(source, filepath, declaration_symbols)

        return declaration_symbols, includes, references

    def _try_regex(
        self, source: str, filepath: str
    ) -> Tuple[List[IvySymbol], List[str], List[SymbolReference]]:
        """Tier 3: Regex-based extraction.

        It needs the ``ivy`` package (``panther_ms_ivy``, a hard dependency): its
        references read Ivy's reserved words (``token_stream.reserved_words()``).

        Every row stores, in ``decl_keyword``, the keyword of the pattern that
        found it; a relation or function written with an ``=`` body stores
        ``derived``.
        """
        symbols: List[IvySymbol] = []
        lines = source.split("\n")

        def _line_range(offset: int) -> Tuple[int, int, int, int]:
            line_idx = source[:offset].count("\n")
            line_len = len(lines[line_idx]) if line_idx < len(lines) else 0
            return (line_idx, 0, line_idx, line_len)

        # Type declarations
        for m in TYPE_RE.finditer(source):
            name = m.group(1)
            rng = _line_range(m.start())
            variants_raw = m.group(2)
            detail = None
            if variants_raw:
                detail = "enum: " + ", ".join(
                    v.strip() for v in variants_raw.split(",") if v.strip()
                )
            symbols.append(
                IvySymbol(
                    name=name,
                    kind=SymbolKind.Class,
                    range=rng,
                    detail=detail or "type",
                    file_path=filepath,
                    decl_keyword="type",
                )
            )

        # Action declarations, an export's or import's ``export action f`` among
        # them
        for m in ACTION_SIG_RE.finditer(source):
            name = m.group(1)
            rng = _line_range(m.start())
            # The match starts with ``export``, ``import`` or ``action``.
            written = m.group(0).split(None, 1)[0]
            symbols.append(
                IvySymbol(
                    name=name,
                    # Method, as the parser and the lexer scan kind an action.
                    kind=SymbolKind.Method,
                    range=rng,
                    detail=action_signature(m.group(2), m.group(3)) or "action",
                    file_path=filepath,
                    decl_keyword=(
                        "action" if written == "action" else f"{written} action"
                    ),
                )
            )

        # Exports and imports: the statement's own row, as Tier 1 gives it,
        # named by the whole path it exports and kept at the root, as every row
        # of this tier is. It sits on the line of that name: the patterns'
        # ``\s+`` crosses a newline, so a two-line ``export`` / ``action f``
        # starts its match on the ``export`` line, while Ivy's parser places
        # the statement on the action's.
        for keyword, pattern in (("export", EXPORT_RE), ("import", IMPORT_RE)):
            for m in pattern.finditer(source):
                name = m.group(1)
                symbols.append(
                    IvySymbol(
                        name=name,
                        kind=SymbolKind.Event,
                        range=_line_range(m.start(1)),
                        detail=f"{keyword} {name}",
                        file_path=filepath,
                        decl_keyword=keyword,
                    )
                )

        tokens = tokenize_by_pattern(source, filepath)

        # Relation declarations
        for m, start in _each_listed(RELATION_RE, tokens):
            name = m.group(1)
            rng = _line_range(start)
            params_raw = m.group(2)
            detail = "relation"
            if params_raw:
                detail = "(" + params_raw.strip() + ")"
            symbols.append(
                IvySymbol(
                    name=name,
                    kind=SymbolKind.Function,
                    range=rng,
                    detail=detail,
                    file_path=filepath,
                    decl_keyword="derived" if _is_defined(m) else "relation",
                )
            )

        # Function declarations
        for m, start in _each_listed(FUNCTION_RE, tokens):
            name = m.group(1)
            rng = _line_range(start)
            params_raw = m.group(2)
            ret_sort = m.group(3)
            detail_parts = []
            if params_raw:
                detail_parts.append("(" + params_raw.strip() + ")")
            if ret_sort:
                detail_parts.append(f": {ret_sort}")
            symbols.append(
                IvySymbol(
                    name=name,
                    kind=SymbolKind.Function,
                    range=rng,
                    detail=" ".join(detail_parts) or "function",
                    file_path=filepath,
                    decl_keyword="derived" if _is_defined(m) else "function",
                )
            )

        # Individual declarations
        for m, start in _each_listed(INDIVIDUAL_RE, tokens):
            name = m.group(1)
            rng = _line_range(start)
            # group(2) is the optional parameter list; the sort is group(3).
            sort_name = m.group(3)
            symbols.append(
                IvySymbol(
                    name=name,
                    kind=SymbolKind.Variable,
                    range=rng,
                    detail=f": {sort_name}" if sort_name else "individual",
                    file_path=filepath,
                    decl_keyword="individual",
                )
            )

        # Parameter and var declarations. A ``var`` in a body of statements is a
        # local variable and gives no row, as in the lexer scan.
        bodies = statement_body_spans(tokens)
        for m, start in _each_listed(PARAMETER_VAR_RE, tokens):
            if any(opening < start < closing for opening, closing in bodies):
                continue
            sort_name = m.group(2)
            keyword = m.group(0).split(None, 1)[0]
            symbols.append(
                IvySymbol(
                    name=m.group(1),
                    kind=SymbolKind.Variable,
                    range=_line_range(start),
                    detail=f": {sort_name}" if sort_name else keyword,
                    file_path=filepath,
                    decl_keyword=keyword,
                )
            )

        # Object/module/isolate declarations
        _KEYWORD_KIND_MAP = {
            "object": SymbolKind.Module,
            "module": SymbolKind.Module,
            "isolate": SymbolKind.Namespace,
        }
        for m in CONTAINER_DECL_RE.finditer(source):
            keyword = m.group(1)
            name = m.group(2)
            rng = _line_range(m.start())
            symbols.append(
                IvySymbol(
                    name=name,
                    kind=_KEYWORD_KIND_MAP.get(keyword, SymbolKind.Module),
                    range=rng,
                    detail=keyword,
                    file_path=filepath,
                    decl_keyword=keyword,
                )
            )

        # Includes
        includes = INCLUDE_RE.findall(source)

        # Extract references using shared regex helper
        references = extract_references_regex(source, filepath, symbols)

        return symbols, includes, references


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _each_listed(
    pattern: "re.Pattern[str]", stream: TokenStream
) -> Iterator[Tuple["re.Match[str]", int]]:
    """Match a declaration's pattern once for each name its keyword declares.

    A pattern reads the keyword and one name. For each further name of a list
    (``individual a : t, b : u``) the pattern is matched again on that name after the
    same keyword, so each match's groups are those of its own name.

    Args:
        pattern: A canonical declaration pattern, the name its first group.
        stream: The source's tokens, read by pattern.

    Yields:
        The match and the offset in the source of what it matched first: the
        declaration, or the further name.
    """
    at = {tok.lexpos: i for i, tok in enumerate(stream.tokens)}
    for match in pattern.finditer(stream.source):
        yield match, match.start()
        keyword = match.group(0).split(None, 1)[0]
        first = at.get(match.start(1))
        if first is None or keyword not in LISTING_WORDS:
            # In a comment or a native block, or a keyword that takes one name.
            continue
        for _name, index, _after in listed_names(stream.tokens, first)[1:]:
            start = stream.tokens[index].lexpos
            further = pattern.match(f"{keyword} {stream.source[start:]}")
            if further is not None:
                yield further, start


def _is_defined(match: "re.Match[str]") -> bool:
    """Tell whether an ``=`` body follows a matched relation's or function's name."""
    return DEFINABLE_BODY_RE.match(match.string, match.start()) is not None


def action_signature(params_raw: Optional[str], ret_raw: Optional[str]) -> str:
    """Write an action's parameter and return lists as Tier 1's detail does.

    Args:
        params_raw: The text between the parameter list's parentheses, as
            ``ACTION_SIG_RE`` captures it (group 2), or None.
        ret_raw: The text between the return list's parentheses (group 3), or None.

    Returns:
        ``(x:t, z:t) returns (r:t)``, each parameter stripped and joined by
        ``", "``; the empty string for an action with neither list.
    """
    parts = []
    if params_raw:
        parts.append(
            "(" + ", ".join(p.strip() for p in params_raw.split(",") if p.strip()) + ")"
        )
    if ret_raw:
        parts.append("returns (" + ret_raw.strip() + ")")
    return " ".join(parts)


def _count_symbols(symbols: List[IvySymbol]) -> int:
    """Count symbols including nested children."""
    total = 0
    for s in symbols:
        total += 1
        total += _count_symbols(s.children)
    return total


def _extract_includes_from_ast(ast_obj: object) -> List[str]:
    """Extract include module names from a parsed Ivy AST.

    The Ivy parser merges included file declarations into the main AST,
    but we can detect include directives by looking for the ``included``
    set attribute, an ``includes`` list, or IncludeDecl nodes.
    """
    includes: List[str] = []

    # Method 1: Check for the ``included`` set (Ivy parser tracks this)
    included_set = getattr(ast_obj, "included", None)
    if included_set and isinstance(included_set, (set, frozenset)):
        return sorted(str(name) for name in included_set)

    # Method 2: Check for an explicit includes list on the AST
    raw_includes = getattr(ast_obj, "includes", None)
    if raw_includes:
        for inc in raw_includes:
            name = getattr(inc, "name", None) or getattr(inc, "relname", None)
            if name:
                includes.append(str(name))
        if includes:
            return includes

    # Method 3: Walk declarations looking for IncludeDecl
    try:
        import ivy.ivy_ast as ia

        for decl in getattr(ast_obj, "decls", []):
            if isinstance(decl, getattr(ia, "IncludeDecl", type(None))):
                name = getattr(decl, "name", None) or getattr(decl, "relname", None)
                if name:
                    includes.append(str(name))
    except ImportError:
        pass

    return includes
