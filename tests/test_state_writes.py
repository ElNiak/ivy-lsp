"""An assignment to a state variable is an edge from the action that makes it.

The action is the one whose body, or whose monitor's body, holds the assignment, and
the variable is named as Ivy's parser names it: a local ``loc:x``, a parameter or a
returned value ``fml:x``, and what an enclosing object declares by its whole name. Both
hold on every extraction tier. The graph keeps each edge's places in ``write_sites``
and counts the assignments that tie no action to a state variable in
``dropped_writes``.
"""

from __future__ import annotations

import logging
from typing import List, Optional

import pytest
from lsprotocol.types import SymbolKind

from ivy_lsp.core.analysis import requirement_graph as requirement_graph_module
from ivy_lsp.core.analysis.requirement_graph import (
    NOT_STATE,
    OUTSIDE_ACTION,
    EdgeType,
    RequirementGraph,
    StateWrite,
)
from ivy_lsp.core.parsing.symbols import IvySymbol
from tests.helpers.requirement_tiers import FILENAME, TIERS, requirements_and_writes

pytestmark = pytest.mark.unit

SOURCE = """#lang ivy1.7
type t
relation seen(X:t)
individual count : t
action send(x:t) = {
    seen(x) := true;
    if x = count {
        count := x
    }
}
after send {
    var held := count;
    held := x;
    count := held
}
object o = {
    individual inside : t
    action step(x:t) = { inside := x }
}
after o.step {
    o.inside := count
}
after init {
    seen(X) := false;
    seen(X) := *
}
"""

A = "/ws/a.ivy"
B = "/ws/b.ivy"


def _row(name: str, keyword: str, file: str, line: int = 0) -> IvySymbol:
    row = IvySymbol(name, SymbolKind.Variable, (line, 0, line, 1), decl_keyword=keyword)
    row.set_file(file)
    return row


def _graph(
    writes: List[StateWrite], rows: Optional[List[IvySymbol]] = None
) -> RequirementGraph:
    """A wired graph of *writes*, over the state variables ``v`` and ``rec``."""
    graph = RequirementGraph()
    for file in sorted({w.file for w in writes}):
        graph.add_file_requirements(file, [], [w for w in writes if w.file == file])
    graph.wire_symbols(
        rows
        or [
            _row("v", "individual", A),
            _row("rec", "individual", A, 1),
            _row("act", "action", A, 2),
        ]
    )
    return graph


def _writes(graph: RequirementGraph) -> List[tuple]:
    return sorted((s, d) for s, t, d in graph.edges if t == EdgeType.WRITES)


class TestTheActionOfAnAssignment:
    @pytest.mark.parametrize("tier", TIERS)
    def test_it_is_the_one_whose_body_holds_it(self, tier):
        _rows, writes = requirements_and_writes(SOURCE, tier)
        assert {w.file for w in writes} == {FILENAME}
        read = sorted((w.line, w.var, w.action) for w in writes)
        assert read == [
            (5, "seen", "send"),
            (7, "count", "send"),
            (12, "loc:held", "send"),
            (13, "count", "send"),
            (17, "o.inside", "o.step"),
            (20, "o.inside", "o.step"),
            (23, "seen", "init"),
            (24, "seen", "init"),
        ]

    @pytest.mark.parametrize("tier", TIERS)
    @pytest.mark.parametrize(
        ("target", "name"),
        [
            ("f(i)", "f"),
            ("f(i).fld", "f.fld"),
            ("f(g(i)).fld(i,y).low", "f.fld.low"),
            ("m[t]", "m[t]"),
            ("m[t].fld", "m[t].fld"),
            ("o.m[t.u].fld(i).low", "o.m[t.u].fld.low"),
            ("(y)", "y"),
            ("(f(i))", "f"),
            ("(f(i)).fld(i).low", "f.fld.low"),
            ("(m[t].fld)", "m[t].fld"),
        ],
    )
    def test_its_target_is_named_without_its_arguments(self, tier, target, name):
        source = (
            "#lang ivy1.7\ntype t\nindividual y : t\nindividual i : t\n"
            f"action go = {{\n    {target} := y;\n    y := {target}\n}}\n"
        )
        _rows, writes = requirements_and_writes(source, tier)
        assert [(w.line, w.var) for w in writes] == [(5, name), (6, "y")]

    @pytest.mark.parametrize("tier", TIERS)
    @pytest.mark.parametrize(
        ("statement", "written"),
        [
            ("(v,y) := x", [(2, "v"), (2, "y")]),
            ("(v,f(i,j).fld,(y)) := x(i,j)", [(2, "v"), (2, "f.fld"), (2, "y")]),
            ("call v := x(i,j)", [(2, "v")]),
            ("call v, f(i,j), y := x(i,j)", [(2, "v"), (2, "f"), (2, "y")]),
            # A call's is on the line of its ``call``, any other on its sign's.
            ("call\n    v,\n    y := x", [(2, "v"), (2, "y")]),
            ("(v,\n    y)\n    := x", [(4, "v"), (4, "y")]),
            ("call x(i,j)", []),
        ],
    )
    def test_each_target_of_a_call_is_one(self, tier, statement, written):
        source = f"#lang ivy1.7\naction go = {{\n    {statement}\n}}\n"
        requirements, writes = requirements_and_writes(source, tier)
        assert requirements == []
        assert sorted((w.line, w.var) for w in writes) == sorted(written)
        assert {w.action for w in writes} <= {"go"}

    @pytest.mark.parametrize("tier", TIERS)
    def test_a_locals_own_value_is_not_read(self, tier):
        # ``t`` and ``srv.idx`` are the locals' types: no variable is written there.
        source = (
            "#lang ivy1.7\ntype t\nobject srv = {\n    type idx\n}\n"
            "individual x : t\nindividual i : srv.idx\naction go(y:t) = {\n"
            "    var h : t := y;\n    var k : srv.idx := i;\n    x := y\n}\n"
        )
        _rows, writes = requirements_and_writes(source, tier)
        assert [(w.line, w.var, w.action) for w in writes] == [(10, "x", "go")]

    @pytest.mark.parametrize("tier", TIERS)
    @pytest.mark.parametrize(
        ("statement", "written"),
        [
            ("x : t := y", ["x"]),
            ("f(y) : t := y", ["f"]),
            ("x : t := *", ["x"]),
            ("if v : t := r(v) { x := y }", ["x"]),
            ("while v : t := r(v) { x := y }", ["x"]),
            ("thunk [later] th(a:t) : runner := { x := y }", ["x"]),
        ],
    )
    def test_a_type_before_the_sign_is_not_the_target(self, tier, statement, written):
        source = (
            "#lang ivy1.7\ntype t\nindividual x : t\nfunction f(X:t) : t\n"
            "relation r(X:t)\ntype runner\nobject runner = { action run(a:t) }\n"
            f"action go(y:t) = {{\n    {statement}\n}}\n"
        )
        _rows, writes = requirements_and_writes(source, tier)
        assert [w.var for w in writes] == written

    @pytest.mark.parametrize("tier", TIERS)
    @pytest.mark.parametrize(
        ("body", "written"),
        [
            ("y := x; o := x", ["fml:y", "fml:o"]),
            ("(y,o) := g", ["fml:y", "fml:o"]),
            ("p.fld := x; q := x", ["fml:p.fld", "q"]),
            ("m[y] := x", ["m[fml:y]"]),
            # A local is one from its ``var`` to the end of its block.
            ("x := y; var x : t; x := y", ["x", "loc:x"]),
            ("if x = y { var x : t := y; x := y }; x := y", ["loc:x", "x"]),
            ("var y := x; y := x; if x = y { y := x }", ["loc:y", "loc:y"]),
            ("local x:t, z:t { x := y; z := y }; x := y", ["loc:x", "loc:z", "x"]),
            # What a test binds is a local where the test holds.
            ("if some x:t, z:t. r(x) { z := x } else { x := y }", ["loc:z", "x"]),
            ("if some (x:t, z:t) r(x) { z := x }; z := y", ["loc:z", "z"]),
            ("if x : t := g { x := y } else { x := y }", ["loc:x", "x"]),
            ("while x : t := g invariant r(x) { x := y }; x := y", ["loc:x", "x"]),
        ],
    )
    def test_one_to_a_local_or_a_parameter_is_marked(self, tier, body, written):
        source = (
            "#lang ivy1.7\ntype t\nindividual x : t\nindividual z : t\n"
            "relation r(X:t)\n"
            f"action go(y:t, ^p:t) returns (o:t) = {{\n    {body}\n}}\n"
        )
        _rows, writes = requirements_and_writes(source, tier)
        assert [w.var for w in writes] == written

    @pytest.mark.parametrize("tier", TIERS)
    @pytest.mark.parametrize(
        ("monitor", "written"),
        [
            # A monitor that names no parameters has those of its action, and one that
            # names some has the rest.
            ("after go", ["x", "fml:y", "fml:z", "fml:o"]),
            ("before go(x:t)", ["fml:x", "y", "fml:z", "fml:o"]),
            ("after go(x:t,y:t) returns (z:t)", ["fml:x", "fml:y", "fml:z", "o"]),
            ("implement go", ["x", "fml:y", "fml:z", "fml:o"]),
            ("after init", ["x", "y", "z", "o"]),
        ],
    )
    def test_a_monitor_knows_its_actions_parameters(self, tier, monitor, written):
        source = (
            "#lang ivy1.7\ntype t\nobject ob = {\n"
            "    action go(y:t,z:t) returns (o:t)\n"
            f"    {monitor} {{ x := t0; y := t0; z := t0; o := t0 }}\n}}\n"
        )
        _rows, writes = requirements_and_writes(source, tier)
        assert [w.var for w in writes] == written

    @pytest.mark.parametrize("tier", TIERS)
    def test_each_half_of_an_around_has_its_own_locals(self, tier):
        source = (
            "#lang ivy1.7\ntype t\naction go(y:t)\naround go {\n"
            "    var x : t;\n    x := y;\n    ...\n    x := y;\n    y := x\n}\n"
        )
        _rows, writes = requirements_and_writes(source, tier)
        assert [(w.line, w.var) for w in writes] == [
            (5, "loc:x"),
            (7, "x"),
            (8, "fml:y"),
        ]

    @pytest.mark.parametrize("tier", TIERS)
    @pytest.mark.parametrize(
        ("declared", "written"),
        [
            # The innermost body that declares the name's first part, above or below.
            ("", "x.fld"),
            ("individual x : t", "x.fld"),
            ("object outer = {{ var x : t\n {inner} }}", "outer.x.fld"),
            ("object outer = {{ {inner}\n individual x : t }}", "outer.x.fld"),
            ("object outer = {{ relation w, x\n {inner} }}", "outer.x.fld"),
            ("object outer = {{ instance x : mm\n {inner} }}", "outer.x.fld"),
            ("object outer = {{ instantiate x : mm\n {inner} }}", "outer.x.fld"),
            ("object outer = {{ object x = {{ var fld : t }}\n {inner} }}", None),
            ("individual x : t\nobject outer = {{ {inner} }}", "x.fld"),
            ("isolate outer = {{ specification {{ var x : t }}\n {inner} }}", None),
        ],
    )
    def test_one_to_what_an_enclosing_body_declares_has_its_whole_name(
        self, tier, declared, written
    ):
        inner = "object inner = { action go = { x.fld := y } }"
        if "{inner}" not in declared:
            declared += "\n{inner}"
        text = declared.format(inner=inner)
        source = f"#lang ivy1.7\ntype t\nmodule mm = {{ var fld : t }}\n{text}\n"
        _rows, [write] = requirements_and_writes(source, tier)
        assert write.var == (written or "outer.x.fld")
        assert write.action in ("inner.go", "outer.inner.go")

    @pytest.mark.parametrize("tier", ["lexer", "regex"])
    def test_one_in_a_modules_body_is_named_by_the_module(self, tier):
        # Ivy's parser reads it at each ``instance`` line instead, by the instance.
        source = (
            "individual st : t\nindividual y : t\nmodule mm(st) = {\n"
            "    individual x : t\n    action go = { x := y; y := x; st := x }\n}\n"
        )
        _rows, writes = requirements_and_writes(source, tier)
        assert [(w.var, w.action) for w in writes] == [
            ("mm.x", "mm.go"),
            ("y", "mm.go"),
            ("mm.st", "mm.go"),
        ]

    @pytest.mark.parametrize("tier", ["lexer", "regex"])
    def test_one_to_what_is_no_name_is_not_read(self, tier):
        # Ivy refuses such a text, so only the light tiers read it.
        source = "action go = {\n    v + := x\n}\n"
        assert requirements_and_writes(source, tier)[1] == []

    @pytest.mark.parametrize("tier", ["lexer", "regex"])
    def test_one_between_two_bodies_has_none(self, tier):
        # Ivy refuses an assignment there, so only the light tiers read one.
        source = "action a = {\n    v := x\n}\nv := y\nafter a {\n    v := z\n}\n"
        _rows, writes = requirements_and_writes(source, tier)
        assert [(w.line, w.action) for w in writes] == [(1, "a"), (3, ""), (5, "a")]

    @pytest.mark.parametrize("tier", ["lexer", "regex"])
    def test_one_in_a_body_that_nothing_closes_has_none(self, tier):
        source = "action a = {\n    v := x\n}\nafter a {\n    v := y\n"
        _rows, writes = requirements_and_writes(source, tier)
        assert [(w.line, w.action) for w in writes] == [(1, "a"), (4, "")]


class TestTheEdges:
    def test_an_edge_has_each_place_of_its_assignments(self):
        graph = _graph(
            [
                StateWrite("v", A, 3, "act"),
                StateWrite("v", A, 5, "act"),
                StateWrite("v", B, 9, "act"),
            ]
        )
        assert _writes(graph) == [("/act", "/v")]
        assert graph.write_sites == {("/act", "/v"): [(A, 3), (A, 5), (B, 9)]}

    def test_an_assignment_to_a_field_writes_its_variable(self):
        graph = _graph([StateWrite("rec.fld", A, 3, "act")])
        assert _writes(graph) == [("/act", "/rec")]

    @pytest.mark.parametrize("name", ["v[k]", "v[k].fld", "v[k.l].fld[m[k]].low"])
    def test_an_assignment_to_a_maps_element_writes_the_map(self, name):
        graph = _graph([StateWrite(name, A, 3, "act")])
        assert _writes(graph) == [("/act", "/v")]

    def test_one_to_no_state_variable_makes_no_edge_and_is_counted(self):
        graph = _graph([StateWrite("held", A, 3, "act"), StateWrite("v", A, 4, "act")])
        assert _writes(graph) == [("/act", "/v")]
        assert graph.dropped_writes == {NOT_STATE: 1, OUTSIDE_ACTION: 0}

    def test_one_in_no_action_is_written_from_its_own_place_and_counted(self):
        graph = _graph([StateWrite("v", A, 3, "")])
        assert _writes(graph) == [(f"{A}:3:write:v", "/v")]
        assert graph.write_sites == {(f"{A}:3:write:v", "/v"): [(A, 3)]}
        assert graph.dropped_writes == {NOT_STATE: 0, OUTSIDE_ACTION: 1}
        # It adds no action.
        assert set(graph.actions) == {"/act"}

    def test_an_action_known_by_its_assignments_alone_is_a_node(self):
        graph = _graph([StateWrite("v", B, 7, "init"), StateWrite("v", A, 9, "init")])
        node = graph.actions["/init"]
        assert (node.file, node.line, node.qualified_name) == (A, 9, "init")

    def test_a_wiring_places_them_afresh(self):
        graph = _graph([StateWrite("v", A, 3, "act")])
        graph.wire_symbols([_row("rec", "individual", A, 1)])
        assert _writes(graph) == []
        assert graph.write_sites == {}
        assert graph.dropped_writes == {NOT_STATE: 1, OUTSIDE_ACTION: 0}

    def test_a_readers_view_follows_the_edges(self):
        snap = _graph(
            [StateWrite("v", A, 3, "act"), StateWrite("rec", A, 4, "other")]
        ).snapshot()
        written = snap.get_state_vars_written_by_action("/act")
        assert [var.id for var in written] == ["/v"]
        assert snap.write_sites == {
            ("/act", "/v"): [(A, 3)],
            ("/other", "/rec"): [(A, 4)],
        }
        assert snap.dropped_writes == {NOT_STATE: 0, OUTSIDE_ACTION: 0}


class TestAFileThatGoes:
    def test_the_edge_stays_while_another_file_makes_it(self):
        graph = _graph([StateWrite("v", A, 3, "act"), StateWrite("v", B, 9, "act")])
        graph.remove_file(B)
        assert _writes(graph) == [("/act", "/v")]
        assert graph.write_sites == {("/act", "/v"): [(A, 3)]}

        graph.remove_file(A)
        assert _writes(graph) == []
        assert graph.write_sites == {}

    def test_the_edge_stays_when_the_actions_own_file_goes(self):
        graph = _graph([StateWrite("v", B, 9, "act")])
        graph.remove_file(A)
        assert _writes(graph) == [("/act", "/v")]

    def test_the_edge_goes_with_the_last_file_that_makes_it(self):
        # The action and the variable are another file's, and stay.
        graph = _graph([StateWrite("v", B, 9, "act")])
        graph.remove_file(B)
        assert _writes(graph) == []
        assert graph.write_sites == {}
        assert set(graph.actions) == {"/act"}
        assert set(graph.state_vars) == {"/v", "/rec"}

    def test_its_counts_go_with_it(self):
        graph = _graph([StateWrite("held", A, 3, "act"), StateWrite("v", B, 4, "")])
        assert graph.dropped_writes == {NOT_STATE: 1, OUTSIDE_ACTION: 1}
        graph.remove_file(A)
        assert graph.dropped_writes == {NOT_STATE: 0, OUTSIDE_ACTION: 1}


def test_a_graph_merged_twice_holds_each_place_once():
    stored = _graph([StateWrite("v", A, 3, "act"), StateWrite("held", A, 4, "act")])
    merged = RequirementGraph()
    merged.merge_from(stored)
    merged.merge_from(stored)
    assert merged.write_sites == stored.write_sites
    assert merged.dropped_writes == stored.dropped_writes
    assert _writes(merged) == _writes(stored)


def test_a_wiring_says_what_it_counted(caplog):
    with caplog.at_level(logging.INFO, logger=requirement_graph_module.__name__):
        _graph([StateWrite("held", A, 3, "act"), StateWrite("v", B, 4, "")])
    [line] = [r.getMessage() for r in caplog.records]
    assert "1 writes to no state variable, 1 in no action" in line


@pytest.mark.parametrize("missing", ["var", "line", "action"])
def test_a_stored_assignment_without_a_key_is_refused(missing):
    row = StateWrite("v", A, 3, "act").to_dict()
    assert StateWrite.from_dict(row, B) == StateWrite("v", B, 3, "act")
    del row[missing]
    with pytest.raises(KeyError, match=missing):
        StateWrite.from_dict(row, B)
