"""Assumption auditing: what a passing isolate actually rests on.

``ivy_check`` reasons over a finite abstraction, so an axiom that is fine during
verification can still be fatal in the generated tester, where an uninterpreted
Ivy sort is registered with ``mk_int`` and becomes an infinite Z3 ``Int``. A
totality (trichotomy) axiom over such a sort forces MBQI to decide a relation
for infinitely many pairs and never converges -- measured at 25 s with no answer
versus ``sat`` in 0.01 s with the single totality line removed. Compilation,
verification and the requirement manifest are all blind to it.

Irreflexivity and transitivity over the same sort are harmless: Z3 satisfies
them with the empty relation. Totality is the killer, so it is the only shape
reported at ERROR severity.

The module is deliberately split the way ``rocq-mcp`` splits
``rocq_assumptions`` from ``rocq_verify``: :func:`collect_assumptions` reports
what is there without judging it, and :func:`audit_assumptions` renders the
verdict. Callers that want to explore use the former; gates use the latter.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

# `name(A, B)` -- a relation or function application with exactly two arguments.
# Two-argument applications are the only shape the order axioms below take.
_BINARY_APP_RE = re.compile(r"\b([A-Za-z_][\w.]*)\s*\(\s*(\w+)\s*,\s*(\w+)\s*\)")

SEVERITY_ERROR = "ERROR"
SEVERITY_INFO = "INFO"

SHAPE_TOTALITY = "totality"
SHAPE_IRREFLEXIVITY = "irreflexivity"
SHAPE_TRANSITIVITY = "transitivity"
SHAPE_OTHER = "other"


@dataclass(frozen=True)
class AxiomFinding:
    """One axiom, its detected shape, and the sorts it constrains."""

    formula: str
    shape: str
    severity: str
    relations: List[str] = field(default_factory=list)
    sorts: List[str] = field(default_factory=list)
    uninterpreted_sorts: List[str] = field(default_factory=list)
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serialisable view of the finding."""
        return {
            "formula": self.formula,
            "shape": self.shape,
            "severity": self.severity,
            "relations": list(self.relations),
            "sorts": list(self.sorts),
            "uninterpreted_sorts": list(self.uninterpreted_sorts),
            "reason": self.reason,
        }


def _domain_sorts_for(relation: str, symbols: Dict[str, Any]) -> List[str]:
    """Resolve a relation's argument sorts from the signature snapshot."""
    sym = symbols.get(relation)
    if sym is None:
        return []
    return list(getattr(sym, "domain_sorts", []) or [])


def _uninterpreted(sorts: Sequence[str], sort_infos: Dict[str, Any]) -> List[str]:
    """Return the subset of ``sorts`` the compiler marked uninterpreted."""
    out: List[str] = []
    for name in sorts:
        info = sort_infos.get(name)
        if info is not None and getattr(info, "is_uninterpreted", False):
            out.append(name)
    return out


def _swapped_pairs(apps: Sequence[tuple]) -> List[str]:
    """Return relations applied to both ``(X, Y)`` and ``(Y, X)``.

    A relation constrained in both argument orders inside one axiom is the
    signature of an order-comparison axiom; combined with a disjunction it is
    the totality shape.
    """
    seen: Dict[str, set] = {}
    for name, a, b in apps:
        seen.setdefault(name, set()).add((a, b))
    return [
        name
        for name, pairs in seen.items()
        if any((b, a) in pairs for a, b in pairs if a != b)
    ]


def classify_axiom(
    formula: str,
    symbols: Optional[Dict[str, Any]] = None,
    sort_infos: Optional[Dict[str, Any]] = None,
) -> AxiomFinding:
    """Classify a single axiom formula and rate its runtime risk.

    Args:
        formula: The axiom's formula string, as captured in the module snapshot.
        symbols: Signature symbols keyed by name, each exposing ``domain_sorts``.
        sort_infos: Sorts keyed by name, each exposing ``is_uninterpreted``.

    Returns:
        An :class:`AxiomFinding`. Severity is ERROR only for a totality axiom
        whose relation ranges over at least one uninterpreted sort; every other
        shape is INFO.
    """
    symbols = symbols or {}
    sort_infos = sort_infos or {}
    text = formula.strip()

    apps = _BINARY_APP_RE.findall(text)
    relations = sorted({name for name, _, _ in apps})
    sorts: List[str] = []
    for rel in relations:
        for s in _domain_sorts_for(rel, symbols):
            if s not in sorts:
                sorts.append(s)
    uninterp = _uninterpreted(sorts, sort_infos)

    def _finding(shape: str, severity: str, reason: str) -> AxiomFinding:
        return AxiomFinding(
            formula=text,
            shape=shape,
            severity=severity,
            relations=relations,
            sorts=sorts,
            uninterpreted_sorts=uninterp,
            reason=reason,
        )

    reflexive = [name for name, a, b in apps if a == b]
    swapped = _swapped_pairs(apps)

    if swapped and "|" in text:
        if uninterp:
            return _finding(
                SHAPE_TOTALITY,
                SEVERITY_ERROR,
                (
                    f"totality over uninterpreted sort(s) {', '.join(uninterp)}: "
                    "the generated tester registers these with mk_int, so Z3 must "
                    "decide the relation over an infinite domain and never "
                    "converges. Verification passes; the tester hangs."
                ),
            )
        return _finding(
            SHAPE_TOTALITY,
            SEVERITY_INFO,
            "totality over interpreted sorts only; the domain is already ordered.",
        )

    if reflexive and "~" in text:
        return _finding(
            SHAPE_IRREFLEXIVITY,
            SEVERITY_INFO,
            "irreflexivity alone is satisfiable by the empty relation.",
        )

    if "->" in text and len({a for _, a, _ in apps} | {b for _, _, b in apps}) >= 3:
        return _finding(
            SHAPE_TRANSITIVITY,
            SEVERITY_INFO,
            "transitivity alone is satisfiable by the empty relation.",
        )

    return _finding(SHAPE_OTHER, SEVERITY_INFO, "no order-axiom shape detected.")


def collect_assumptions(snapshot: Any) -> Dict[str, Any]:
    """Report the assumptions a module rests on, without judging them.

    This is the introspection half. It answers "what does this isolate assume?"
    and leaves policy to :func:`audit_assumptions`.

    Args:
        snapshot: A ``ModuleSnapshot`` exposing ``axioms`` and ``signature``.

    Returns:
        A dict with ``axioms`` (classified findings), ``axiom_count``,
        ``uninterpreted_sorts`` (every uninterpreted sort in the signature),
        and ``isolates``.
    """
    signature = getattr(snapshot, "signature", None)
    symbols = getattr(signature, "symbols", {}) or {}
    sort_infos = getattr(signature, "sorts", {}) or {}

    findings = [
        classify_axiom(f, symbols, sort_infos)
        for f in (getattr(snapshot, "axioms", []) or [])
    ]
    return {
        "axioms": [f.to_dict() for f in findings],
        "axiom_count": len(findings),
        "uninterpreted_sorts": sorted(
            name
            for name, info in sort_infos.items()
            if getattr(info, "is_uninterpreted", False)
        ),
        "isolates": list(getattr(snapshot, "isolates", []) or []),
    }


def audit_assumptions(snapshot: Any) -> Dict[str, Any]:
    """Render a trust verdict over a module's assumptions.

    Args:
        snapshot: A ``ModuleSnapshot`` exposing ``axioms`` and ``signature``.

    Returns:
        The :func:`collect_assumptions` payload plus ``trusted`` (False when any
        ERROR-severity axiom is present), ``errors``, and a one-line ``summary``.
        A ``trusted: False`` verdict means a passing ``ivy_verify`` does not
        imply a runnable tester.
    """
    report = collect_assumptions(snapshot)
    errors = [a for a in report["axioms"] if a["severity"] == SEVERITY_ERROR]
    report["errors"] = errors
    report["trusted"] = not errors
    report["summary"] = (
        f"{len(errors)} axiom(s) make the generated tester unsolvable; "
        "a PASS from ivy_verify does not imply a runnable tester."
        if errors
        else f"{report['axiom_count']} axiom(s) reviewed; no divergent shapes found."
    )
    return report
