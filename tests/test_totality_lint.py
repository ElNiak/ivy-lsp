"""Tests for the totality-axiom structural lint rule.

The rule is the edit-time half of catalog entry #407; `ivy_assumptions` is the
sound half. It is deliberately conservative -- it fires only when the relation,
its argument sort and the axiom all live in one file with no `interpret` for
that sort -- because a lint that runs on every edit must not cry wolf. The
cases below pin both directions: it catches the shape that cost BGP four
months, and stays silent on the three near-misses that surround it.
"""

from lsprotocol import types as lsp

from ivy_lsp.core.structural_lint import (  # noqa: E402
    check_totality_over_uninterpreted_sort,
)

# Verbatim shape from bgp_type.ivy:19-22.
BGP = """#lang ivy1.7
type bgp_id
relation bgp_id_lt(X:bgp_id, Y:bgp_id)
axiom forall X. ~bgp_id_lt(X, X)
axiom forall X, Y. bgp_id_lt(X,Y) | bgp_id_lt(Y,X) | X = Y
axiom forall X, Y, Z. bgp_id_lt(X,Y) & bgp_id_lt(Y,Z) -> bgp_id_lt(X,Z)
"""


class TestFires:
    def test_flags_the_bgp_shape(self):
        diags = check_totality_over_uninterpreted_sort(BGP, "bgp_type.ivy")
        assert len(diags) == 1
        d = diags[0]
        assert d.code == "ivy.axiom.totalityOverUninterpretedSort"
        assert d.severity == lsp.DiagnosticSeverity.Error
        assert "bgp_id" in d.message

    def test_flags_only_the_totality_line(self):
        """Line 4 is the totality axiom; 3 and 5 are the harmless ones."""
        diags = check_totality_over_uninterpreted_sort(BGP, "bgp_type.ivy")
        assert [d.line for d in diags] == [4]

    def test_fires_without_the_equality_disjunct(self):
        src = """#lang ivy1.7
type t
relation lt(X:t, Y:t)
axiom forall X, Y. lt(X,Y) | lt(Y,X)
"""
        assert len(check_totality_over_uninterpreted_sort(src, "f.ivy")) == 1


class TestStaysSilent:
    def test_interpreted_sort_is_not_a_finding(self):
        """Int already orders an interpreted sort -- the QUIC case."""
        src = BGP.replace("type bgp_id", "type bgp_id\ninterpret bgp_id -> bv[32]")
        assert check_totality_over_uninterpreted_sort(src, "f.ivy") == []

    def test_irreflexivity_and_transitivity_alone(self):
        """Z3 satisfies both with the empty relation; flagging them is noise."""
        src = """#lang ivy1.7
type t
relation lt(X:t, Y:t)
axiom forall X. ~lt(X, X)
axiom forall X, Y, Z. lt(X,Y) & lt(Y,Z) -> lt(X,Z)
"""
        assert check_totality_over_uninterpreted_sort(src, "f.ivy") == []

    def test_type_declared_in_another_file(self):
        """Conservative by design: the sort may be interpreted where declared."""
        src = """#lang ivy1.7
relation lt(X:t, Y:t)
axiom forall X, Y. lt(X,Y) | lt(Y,X) | X = Y
"""
        assert check_totality_over_uninterpreted_sort(src, "f.ivy") == []

    def test_relation_declared_in_another_file(self):
        src = """#lang ivy1.7
type t
axiom forall X, Y. lt(X,Y) | lt(Y,X) | X = Y
"""
        assert check_totality_over_uninterpreted_sort(src, "f.ivy") == []

    def test_conjunction_is_not_totality(self):
        src = """#lang ivy1.7
type t
relation lt(X:t, Y:t)
axiom forall X, Y. lt(X,Y) & lt(Y,X) -> X = Y
"""
        assert check_totality_over_uninterpreted_sort(src, "f.ivy") == []

    def test_non_axiom_lines_are_ignored(self):
        src = """#lang ivy1.7
type t
relation lt(X:t, Y:t)
invariant forall X, Y. lt(X,Y) | lt(Y,X) | X = Y
"""
        assert check_totality_over_uninterpreted_sort(src, "f.ivy") == []

    def test_empty_source(self):
        assert check_totality_over_uninterpreted_sort("", "f.ivy") == []


class TestWiring:
    def test_registered_in_the_diagnostic_registry(self):
        """IvyDiagnostic refuses an unregistered code, so this must exist."""
        from ivy_lsp.core.diagnostics.codes import DIAGNOSTIC_REGISTRY

        d = DIAGNOSTIC_REGISTRY["ivy.axiom.totalityOverUninterpretedSort"]
        assert d.source == "ivy-lint"
        assert d.default_severity == lsp.DiagnosticSeverity.Error

    def test_reachable_from_the_mcp_structural_path(self):
        import inspect

        from ivy_lsp.mcp import context

        assert "check_totality_over_uninterpreted_sort" in inspect.getsource(context)

    def test_reachable_from_the_lsp_path(self):
        import inspect

        from ivy_lsp.lsp.diagnostics import compute

        assert "check_totality_over_uninterpreted_sort" in inspect.getsource(compute)


class TestRelationNamesWrittenWithDots:
    """A relation's name written with dots is read whole, in its declaration and its axiom."""

    def test_fires_on_a_relation_written_with_dots(self):
        src = """#lang ivy1.7
type t
relation a.lt(X:t, Y:t)
axiom forall X, Y. a.lt(X,Y) | a.lt(Y,X)
"""
        diags = check_totality_over_uninterpreted_sort(src, "f.ivy")
        assert [d.line for d in diags] == [3]
        assert "uninterpreted sort t." in diags[0].message

    def test_an_axiom_over_another_prefix_stays_silent(self):
        src = """#lang ivy1.7
type t
relation a.lt(X:t, Y:t)
axiom forall X, Y. b.lt(X,Y) | b.lt(Y,X)
"""
        assert check_totality_over_uninterpreted_sort(src, "f.ivy") == []
