"""Tests for the assumption auditor.

The fixtures are the verbatim axioms from bgp_type.ivy:19-22, the set that hung
BGP from 2026-04-28 to 2026-08-28 while ivy_compile, ivy_check and the manifest
all reported healthy. The totality line is the defect; irreflexivity and
transitivity beside it are harmless, and the auditor must say so rather than
flagging every order axiom.
"""

import sys
from pathlib import Path

import pytest

IVY_ROOT = Path(__file__).resolve().parent.parent
if str(IVY_ROOT) not in sys.path:
    sys.path.insert(0, str(IVY_ROOT))

from ivy_lsp.core.analysis.assumptions import (  # noqa: E402
    SEVERITY_ERROR,
    SEVERITY_INFO,
    SHAPE_IRREFLEXIVITY,
    SHAPE_TOTALITY,
    SHAPE_TRANSITIVITY,
    audit_assumptions,
    classify_axiom,
    collect_assumptions,
)
from ivy_lsp.core.semantic.snapshots import (  # noqa: E402
    ModuleSnapshot,
    SignatureSnapshot,
    SortInfo,
    SymbolInfo,
)

IRREFLEXIVITY = "forall X. ~bgp_id_lt(X, X)"
TOTALITY = "forall X, Y. bgp_id_lt(X,Y) | bgp_id_lt(Y,X) | X = Y"
TRANSITIVITY = "forall X, Y, Z. bgp_id_lt(X,Y) & bgp_id_lt(Y,Z) -> bgp_id_lt(X,Z)"


def _signature(*, uninterpreted: bool) -> SignatureSnapshot:
    """BGP's signature: one sort, one binary relation over it."""
    return SignatureSnapshot(
        sorts={"bgp_id": SortInfo(name="bgp_id", is_uninterpreted=uninterpreted)},
        symbols={
            "bgp_id_lt": SymbolInfo(
                name="bgp_id_lt",
                is_relation=True,
                domain_sorts=["bgp_id", "bgp_id"],
            )
        },
    )


def _snapshot(*, uninterpreted: bool) -> ModuleSnapshot:
    return ModuleSnapshot(
        signature=_signature(uninterpreted=uninterpreted),
        axioms=[IRREFLEXIVITY, TOTALITY, TRANSITIVITY],
        isolates=["bgp_protocol"],
    )


class TestClassifyAxiom:
    def test_totality_over_uninterpreted_sort_is_an_error(self):
        finding = classify_axiom(
            TOTALITY,
            _signature(uninterpreted=True).symbols,
            _signature(uninterpreted=True).sorts,
        )
        assert finding.shape == SHAPE_TOTALITY
        assert finding.severity == SEVERITY_ERROR
        assert finding.uninterpreted_sorts == ["bgp_id"]
        assert "mk_int" in finding.reason

    def test_totality_over_interpreted_sort_is_not_an_error(self):
        """The QUIC control: an ordered numeric sort needs no such warning.

        QUIC's mk_int sorts are genuine ordinals, so Int already orders them and
        the same axiom shape is harmless. Flagging it would make the auditor
        noise rather than signal.
        """
        finding = classify_axiom(
            TOTALITY,
            _signature(uninterpreted=False).symbols,
            _signature(uninterpreted=False).sorts,
        )
        assert finding.shape == SHAPE_TOTALITY
        assert finding.severity == SEVERITY_INFO
        assert finding.uninterpreted_sorts == []

    def test_irreflexivity_is_harmless(self):
        sig = _signature(uninterpreted=True)
        finding = classify_axiom(IRREFLEXIVITY, sig.symbols, sig.sorts)
        assert finding.shape == SHAPE_IRREFLEXIVITY
        assert finding.severity == SEVERITY_INFO

    def test_transitivity_is_harmless(self):
        sig = _signature(uninterpreted=True)
        finding = classify_axiom(TRANSITIVITY, sig.symbols, sig.sorts)
        assert finding.shape == SHAPE_TRANSITIVITY
        assert finding.severity == SEVERITY_INFO

    def test_unknown_relation_does_not_raise(self):
        finding = classify_axiom("forall X. mystery(X, X)", {}, {})
        assert finding.severity == SEVERITY_INFO
        assert finding.sorts == []


class TestCollectAssumptions:
    def test_reports_without_judging(self):
        """The introspection half names the axioms but renders no verdict."""
        report = collect_assumptions(_snapshot(uninterpreted=True))
        assert report["axiom_count"] == 3
        assert report["uninterpreted_sorts"] == ["bgp_id"]
        assert report["isolates"] == ["bgp_protocol"]
        assert "trusted" not in report
        assert "summary" not in report

    def test_empty_module_is_handled(self):
        report = collect_assumptions(ModuleSnapshot())
        assert report["axiom_count"] == 0
        assert report["uninterpreted_sorts"] == []


class TestAuditAssumptions:
    def test_bgp_axiom_set_is_untrusted(self):
        """The exact set that passed every check for four months must fail here."""
        report = audit_assumptions(_snapshot(uninterpreted=True))
        assert report["trusted"] is False
        assert len(report["errors"]) == 1
        assert report["errors"][0]["shape"] == SHAPE_TOTALITY
        assert "does not imply a runnable tester" in report["summary"]

    def test_same_axioms_over_interpreted_sort_are_trusted(self):
        report = audit_assumptions(_snapshot(uninterpreted=False))
        assert report["trusted"] is True
        assert report["errors"] == []

    def test_module_without_axioms_is_trusted(self):
        report = audit_assumptions(
            ModuleSnapshot(signature=_signature(uninterpreted=True))
        )
        assert report["trusted"] is True
        assert "no divergent shapes" in report["summary"]


BGP_SOURCE = """#lang ivy1.7

type bgp_id
relation bgp_id_lt(X:bgp_id, Y:bgp_id)
axiom forall X. ~bgp_id_lt(X, X)
axiom forall X, Y. bgp_id_lt(X,Y) | bgp_id_lt(Y,X) | X = Y
axiom forall X, Y, Z. bgp_id_lt(X,Y) & bgp_id_lt(Y,Z) -> bgp_id_lt(X,Z)
"""


@pytest.fixture(scope="class")
def real_snapshot(tmp_path_factory):
    """The BGP fixture's snapshot from one real compile in a spawned child."""
    pytest.importorskip("ivy.ivy_compiler")
    from ivy_lsp.core.adapters.compiler_adapter import CompilerAdapter
    from ivy_lsp.core.compilation.compiler_manager import CompilerManager

    path = tmp_path_factory.mktemp("bgp") / "bgp_min.ivy"
    path.write_text(BGP_SOURCE)
    manager = CompilerManager(staging_dir=None, timeout=60.0)
    try:
        result = CompilerAdapter(manager).compile(BGP_SOURCE, str(path))
    finally:
        manager.shutdown()
    assert result.success, f"fixture must compile: {result.errors}"
    assert result.module_snapshot is not None
    return result.module_snapshot


class TestAgainstTheRealCompiler:
    """End-to-end over CompilerAdapter and a real CompilerManager.

    The unit tests above construct SymbolInfo/SortInfo directly, so they cannot
    see whether the compiler actually populates the two fields the audit depends
    on. A snapshot constructor once left `is_uninterpreted` and `domain_sorts`
    at their defaults: every sort read as interpreted, so the BGP axiom set
    audited as trusted while the compile reported success. These tests pin the
    real path -- the compile child's IR through `ModuleSnapshot.from_ir` -- so
    that cannot regress silently.
    """

    def test_compiler_marks_the_sort_uninterpreted(self, real_snapshot):
        sig = real_snapshot.signature
        assert sig.sorts["bgp_id"].is_uninterpreted is True

    def test_compiler_populates_relation_domain_sorts(self, real_snapshot):
        sig = real_snapshot.signature
        assert sig.symbols["bgp_id_lt"].domain_sorts == ["bgp_id", "bgp_id"]

    def test_compiler_marks_the_relation(self, real_snapshot):
        sig = real_snapshot.signature
        assert sig.symbols["bgp_id_lt"].is_relation is True
        assert sig.relations == ["bgp_id_lt"]

    def test_real_bgp_axioms_audit_as_untrusted(self, real_snapshot):
        report = audit_assumptions(real_snapshot)
        assert report["trusted"] is False
        errors = report["errors"]
        assert len(errors) == 1
        assert errors[0]["shape"] == SHAPE_TOTALITY
        assert "bgp_id" in errors[0]["uninterpreted_sorts"]

    def test_each_real_axiom_keeps_its_label(self, real_snapshot):
        axioms = real_snapshot.axioms
        assert len(axioms) == 3
        assert all(a.startswith("[") and "] " in a for a in axioms), axioms
