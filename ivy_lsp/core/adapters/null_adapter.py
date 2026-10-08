"""Null (no-op) adapter implementations for graceful degradation.

Used when z3/ivy dependencies are unavailable.  Every method returns
empty or failure results so the pipeline can still run Tier 1 analysis.
"""

from __future__ import annotations

from typing import Any, Callable, List, Optional

from ivy_lsp.core.adapters.protocols import CompileResult, TypeAnnotation


class NullAstEnrichmentAdapter:
    """No-op enrichment adapter that returns no type annotations."""

    def extract_type_info(
        self, ast: Any, filename: str, source: str
    ) -> List[TypeAnnotation]:
        """Return an empty list of type annotations."""
        return []


class NullCompilerAdapter:
    """No-op compiler adapter that returns a failed CompileResult."""

    def compile(self, source: str, filename: str) -> CompileResult:
        """Return a failed CompileResult without compiling."""
        return CompileResult(success=False, errors=[])

    def compile_background(
        self,
        source: str,
        filename: str,
        callback: Optional[Callable[[CompileResult], None]] = None,
    ) -> None:
        """Invoke callback immediately with a failed result."""
        if callback is not None:
            callback(CompileResult(success=False, errors=[]))
