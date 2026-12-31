"""Intermediate Representation dataclasses for subprocess serialization.

Leaf types (SortIR, SymbolIR, etc.) are frozen with immutable collections
(tuple, frozenset).  The top-level CompiledModuleIR is frozen at the
attribute level but contains Dict fields that are shallowly mutable.
All values survive pickle round-trips without requiring Z3 or Ivy imports.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, FrozenSet, Literal, Optional, Sequence, Tuple

# Why a compile produced no usable result.  Closed set: never widened.  The
# parent sets the first four on the path that produced the result; ``stale``
# is the bulk run's, for a result whose include closure changed while it
# compiled, or whose own file on disk no longer holds the text it compiled
# when it held it at submission, or that the manager withdrew.
COMPILE_CAUSES: tuple[str, ...] = (
    "queue_timeout",
    "compile_error",
    "crashed",
    "timed_out",
    "stale",
)

# Why a result was withdrawn by the manager itself.  Record-only: a marker is
# never a cause and COMPILE_CAUSES is never widened to hold one.  The bulk run
# counts a marked result as its own ``stale``.  ``superseded`` is set when a
# newer submission of the same file replaces this one; ``cancelled`` is set by
# the manager's shutdown, on every compile it holds, running or queued, and on
# every submission made after it, and by a waiting caller that is cancelled, on
# its own compile.
COMPILE_MARKERS: tuple[str, ...] = ("superseded", "cancelled")


@dataclass(frozen=True)
class SortIR:
    """IR representation of an Ivy sort (type).

    Captures sort metadata including whether it is enumerated
    (finite set of named constructors) or uninterpreted (abstract).
    """

    name: str
    arity: int = 0
    is_uninterpreted: bool = False
    is_enumerated: bool = False
    constructors: Tuple[str, ...] = field(default_factory=tuple)
    interpretation: Optional[str] = None


@dataclass(frozen=True)
class SymbolIR:
    """IR representation of an Ivy symbol (function/relation/destructor).

    Captures the symbol's signature including domain and range sorts,
    and classification flags.
    """

    name: str
    sort_str: str = ""
    domain_sorts: Tuple[str, ...] = field(default_factory=tuple)
    range_sort: str = ""
    is_destructor: bool = False
    is_constructor: bool = False
    is_relation: bool = False


@dataclass(frozen=True)
class ActionIR:
    """IR representation of an Ivy action.

    Captures formal parameters and returns as string representations,
    plus export/import status.
    """

    name: str
    formal_params: Tuple[str, ...] = field(default_factory=tuple)
    formal_returns: Tuple[str, ...] = field(default_factory=tuple)
    is_exported: bool = False
    is_imported: bool = False


@dataclass(frozen=True)
class MixinIR:
    """IR representation of an Ivy mixin (before/after/around advice).

    A mixin attaches a mixer action to run before, after, or around a
    mixee action.
    """

    mixer: str
    mixee: str
    kind: Literal["before", "after", "around"] = "before"


@dataclass(frozen=True)
class IsolateIR:
    """IR representation of an Ivy isolate (verification unit).

    An isolate partitions the specification into verified components
    (whose properties are checked) and present components (assumed correct).
    """

    name: str
    verified_components: Tuple[str, ...] = field(default_factory=tuple)
    present_components: Tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class LabeledFormulaIR:
    """IR representation of a labeled formula (invariant/axiom/conjecture).

    Captures the formula as a string along with metadata about its
    classification and source location.
    """

    label: str
    formula_str: str
    lineno: Optional[int] = None
    temporal: bool = False
    is_assumed: bool = False


@dataclass(frozen=True)
class RequirementIR:
    """IR representation of a requirement (pre/postcondition/assertion).

    Links a formula to a specific action, with classification of the
    requirement kind and how it is attached (via mixin or directly).
    """

    action_name: str
    kind: Literal["require", "ensure", "assume", "assert"] = "require"
    formula_str: str = ""
    mixin_kind: Literal["before", "after", "around", "implement", "direct"] = "direct"


@dataclass(frozen=True)
class CompiledModuleIR:
    """Top-level container holding the full IR of a compiled Ivy module.

    This is the wire format sent from the compilation subprocess back to
    the LSP process via ``multiprocessing.Pipe``.  Every field uses only
    Python primitives so the dataclass survives ``pickle`` round-trips
    without requiring Z3 or Ivy imports on the receiving side.
    """

    # --- collected sub-IRs ---
    sorts: Dict[str, SortIR] = field(default_factory=dict)
    symbols: Dict[str, SymbolIR] = field(default_factory=dict)
    actions: Dict[str, ActionIR] = field(default_factory=dict)
    public_actions: FrozenSet[str] = field(default_factory=frozenset)
    mixins: Dict[str, Tuple[MixinIR, ...]] = field(default_factory=dict)
    isolates: Dict[str, IsolateIR] = field(default_factory=dict)

    # --- labeled formulas ---
    labeled_axioms: Tuple[LabeledFormulaIR, ...] = field(default_factory=tuple)
    labeled_properties: Tuple[LabeledFormulaIR, ...] = field(default_factory=tuple)
    labeled_conjectures: Tuple[LabeledFormulaIR, ...] = field(default_factory=tuple)
    definitions: Tuple[LabeledFormulaIR, ...] = field(default_factory=tuple)

    # --- requirements ---
    requirements: Tuple[RequirementIR, ...] = field(default_factory=tuple)

    # --- structural metadata ---
    hierarchy: Dict[str, FrozenSet[str]] = field(default_factory=dict)
    exports: Tuple[str, ...] = field(default_factory=tuple)
    imports: Tuple[str, ...] = field(default_factory=tuple)
    aliases: Dict[str, str] = field(default_factory=dict)
    delegates: Tuple[str, ...] = field(default_factory=tuple)
    mixord: Tuple[str, ...] = field(default_factory=tuple)
    sort_order: Tuple[str, ...] = field(default_factory=tuple)
    symbol_order: Tuple[str, ...] = field(default_factory=tuple)

    # --- compilation metadata ---
    errors: Tuple[str, ...] = field(default_factory=tuple)
    success: bool = False
    source_file: str = ""
    compile_duration: float = 0.0
    # One of COMPILE_CAUSES on a failed result, None on success.  The compile
    # child never sets it (hence the default); the parent assigns it.
    cause: Optional[str] = None
    # One of COMPILE_MARKERS when the manager withdrew the result itself, else
    # None.  A marked result is a failure and carries no cause.
    marker: Optional[str] = None
    # True when the manager found the include closure changed between the
    # compile's submission and its delivery, or its own file on disk no
    # longer holds the text it compiled, when it held it at submission.
    # Record-only, like the marker: it is never a cause, and a success stays
    # a success.  The compile child never sets it (hence the default).
    closure_changed: bool = False
    # The manager's count of the submissions it was asked for, set when it
    # delivers this result.  It is never stored with a cache entry, and is
    # compared only between results for one file.  The compile child never
    # sets it; it is None when no manager delivered the result.
    submission_order: Optional[int] = None

    def __post_init__(self) -> None:
        """Validate that success, errors, cause and marker are not contradictory."""
        if self.success and self.errors:
            raise ValueError(
                "CompiledModuleIR: success=True is incompatible with non-empty errors"
            )
        if self.cause is not None:
            if self.success:
                raise ValueError(
                    "CompiledModuleIR: success=True is incompatible with a cause"
                )
            if self.cause not in COMPILE_CAUSES:
                raise ValueError(
                    f"CompiledModuleIR: cause {self.cause!r} not in {COMPILE_CAUSES}"
                )
        if self.marker is not None:
            if self.marker not in COMPILE_MARKERS:
                raise ValueError(
                    f"CompiledModuleIR: marker {self.marker!r} not in {COMPILE_MARKERS}"
                )
            if self.success:
                raise ValueError(
                    "CompiledModuleIR: success=True is incompatible with a marker"
                )
            if self.cause is not None:
                raise ValueError("CompiledModuleIR: a marked result carries no cause")

    @staticmethod
    def empty(
        source_file: str,
        errors: Optional[Sequence[str]] = None,
        duration: float = 0.0,
        cause: Optional[str] = None,
        marker: Optional[str] = None,
    ) -> "CompiledModuleIR":
        """Create a failed / empty IR with only metadata populated.

        Useful for returning a well-typed result when compilation fails
        or when a stub IR is needed for testing.

        Args:
            source_file: The file the compile was for.
            errors: Error messages, first one first.
            duration: Seconds the attempt took.
            cause: One of :data:`COMPILE_CAUSES`, or None when the producer
                does not know it (the parent assigns it).
            marker: One of :data:`COMPILE_MARKERS` when the manager withdrew
                the result itself (then *cause* must be None), else None.

        Returns:
            A ``success=False`` IR.

        Raises:
            ValueError: If *cause* is not in :data:`COMPILE_CAUSES`, *marker*
                is not in :data:`COMPILE_MARKERS`, or both are given.
        """
        return CompiledModuleIR(
            source_file=source_file,
            errors=tuple(errors) if errors is not None else (),
            compile_duration=duration,
            success=False,
            cause=cause,
            marker=marker,
        )
