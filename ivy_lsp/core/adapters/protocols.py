"""Protocol interfaces for the Ivy LSP analysis pipeline.

Defines runtime-checkable Protocol classes that isolate ivy internal
imports behind clean interfaces.  Adapters implement these Protocols;
the AnalysisPipeline depends only on the Protocols, never on ivy
internals directly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    List,
    Optional,
    Protocol,
    runtime_checkable,
)

from ivy_lsp.core.parsing.parser_session import ParseResult

if TYPE_CHECKING:
    from ivy_lsp.core.compilation.ir import CompiledModuleIR
    from ivy_lsp.core.semantic.snapshots import ModuleSnapshot, SignatureSnapshot


# ---------------------------------------------------------------------------
# Data classes returned by adapters
# ---------------------------------------------------------------------------


@dataclass
class TypeAnnotation:
    """Type information extracted from an AST declaration.

    An action's annotation has ``sort_name`` ``"action"``, which marks it as an
    action; ``params`` holds each formal parameter as ``name:sort``, and
    ``return_sort``, despite its name, every formal return the same way, joined
    by ``", "`` (``ok:bool``, ``a:t, b:u``): the text the converter keeps from a
    row's ``returns (…)``. Neither carries the ``fml:`` prefix of Ivy's parse.
    """

    name: str
    qualified_name: str
    sort_name: Optional[str] = None
    arity: int = 0
    params: List[str] = field(default_factory=list)
    return_sort: Optional[str] = None
    is_enum: bool = False
    variants: List[str] = field(default_factory=list)
    file: Optional[str] = None
    line: int = 0


@dataclass
class CompileError:
    """A single error from the Ivy compiler."""

    message: str
    file: Optional[str] = None
    line: int = 0
    col: int = 0


@dataclass
class CompileResult:
    """Result of compiling an Ivy source file through the full compiler."""

    success: bool = False
    errors: List[CompileError] = field(default_factory=list)
    module_snapshot: Optional["ModuleSnapshot"] = None
    signature_snapshot: Optional["SignatureSnapshot"] = None
    # Record-only: a value from ``ir.COMPILE_MARKERS`` when the compile manager
    # withdrew the result itself (``superseded``, ``cancelled``), else None.
    marker: Optional[str] = None
    # A failed compile's cause, from ``ir.COMPILE_CAUSES`` (``compile_error``
    # only when the compile ran and reported errors), else None.
    cause: Optional[str] = None
    # The compiled module's record this result was made from, when the
    # compile manager delivered one; None otherwise.
    ir: Optional["CompiledModuleIR"] = None
    # Record-only, from ``ir.closure_changed``: the compile's include closure
    # changed between its submission and its delivery, or its own file on
    # disk no longer holds the text it compiled, when it held it at
    # submission.  No enrichment is taken from such a result.
    closure_changed: bool = False
    # Record-only, from ``ir.submission_order``: the compile manager's order
    # of the submission this result was delivered for, comparable only
    # between results for one file; None when no manager delivered it.
    submission_order: Optional[int] = None


# ---------------------------------------------------------------------------
# Protocol definitions
# ---------------------------------------------------------------------------


@runtime_checkable
class IParserAdapter(Protocol):
    """Parses Ivy source text into an AST."""

    def parse(self, source: str, filename: str) -> ParseResult:
        """Parse Ivy source text and return a ParseResult."""
        ...


@runtime_checkable
class IAstEnrichmentAdapter(Protocol):
    """Extracts type annotations from a parsed AST."""

    def extract_type_info(
        self, ast: Any, filename: str, source: str
    ) -> List[TypeAnnotation]:
        """Extract type annotations from a parsed AST."""
        ...


@runtime_checkable
class ICompilerAdapter(Protocol):
    """Compiles Ivy source through the full compiler pipeline."""

    def compile(self, source: str, filename: str) -> CompileResult:
        """Compile Ivy source and return a CompileResult."""
        ...

    def compile_background(
        self,
        source: str,
        filename: str,
        callback: Optional[Callable[[CompileResult], None]] = None,
    ) -> None:
        """Submit a compile; call *callback* with its one result.

        The submission runs on the calling thread. The result may be
        delivered there (a served cache hit, an adapter that compiles
        nothing) or on another thread (a compile that ran in the
        background). Implementations that do not support background
        compilation may fall back to synchronous compilation in the calling
        thread.
        """
        ...
