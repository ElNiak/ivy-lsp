"""An instance expansion carries a mark, on its row and on its node of the graph.

An expansion is a declaration that an ``instance`` or ``instantiate`` statement copies
from a module into a scope, named by that scope (``v1.set``). The module body's
statement is the declaration, and a requirement in the module is on its names, so no
hint that something is unconstrained, unguarded or unused names an expansion.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, List, Tuple

import pytest

from ivy_lsp.core.parsing.ast_to_symbols import library_declarations
from ivy_lsp.core.parsing.parser_session import IvyParserWrapper
from ivy_lsp.core.parsing.symbols import (
    MONITOR_KEYWORDS,
    IvySymbol,
    iter_qualified_rows,
)
from ivy_lsp.core.parsing.tiered_extractor import TieredExtractor
from ivy_lsp.lsp.diagnostics.compute import compute_diagnostics
from tests.helpers.graph_producers import (
    build_stored_graphs,
    language_server_indexer,
    mcp_build_graph,
    stored_graph,
)

pytestmark = pytest.mark.unit

MAIN = "protocol-testing/p/main.ivy"
OTHER = "protocol-testing/p/other_mod.ivy"

OTHER_TEXT = """#lang ivy1.7
module far_ops = {
    action reach
}
"""

TEXT = """#lang ivy1.7
include other_mod
type t
object sibling = {
    action set(x:t)
}
module ops = {
    individual cnt : t
    action set(x:t)
    after set {
        ensure x = x
    }
    action get(x:t) = {
        cnt := x
    }
}
object v1 = {
    instantiate ops
}
instance v2 : ops
module outer = {
    instance i : ops
    action run(x:t)
}
instance o : outer
instance f : far_ops
action plain(x:t)
before v1.set {
    require x = x
}
individual own : t
"""

COPIED = {
    f"{scope}.{name}": line
    for scope, line in (("v1", 17), ("v2", 19), ("o.i", 24))
    for name in ("cnt", "set", "get")
}
COPIED.update({"o.i": 24, "o.run": 24, "f.reach": 25})
OWN = ["plain", "sibling.set"]

EVERY_KIND = """#lang ivy1.7
type t
individual mine : t
attribute mine.weight = "1"
module inner = {
    type this
    relation held(X:this)
    action go(x:this)
}
module every(elt) = {
    relation rel(X:elt)
    relation rel_body(X:elt) = X = X
    function fun(X:elt) : elt
    function fun_body(X:elt) : elt = X
    individual ind : elt
    var varied : elt
    parameter par : elt
    parameter par_default : bool = true
    derived der(X:elt) = X = X
    destructor des(X:elt) : bool
    constructor cons(X:elt) : elt
    type sort
    type color = {red, green}
    type rec = struct {
        fld : elt
    }
    variant part of sort = struct {
        inside : elt
    }
    alias again = elt
    action act(x:elt) = {
        ind := x
    }
    import action imported(x:elt)
    export action exported(x:elt)
    export act
    object ob = {
        individual deep : elt
        object low = {
            relation lowest(X:elt)
        }
    }
    module sub = {
        relation nested(X:elt)
        attribute nested.weight = "3"
    }
    instance first : inner
    instance second : sub
    definition [def_named] ind = ind
    property [prop] X:elt = X
    axiom [ax] X:elt = X
    conjecture [conj] X:elt = X
    invariant [inv] X:elt = X
    interpret sort -> bv[8]
    schema sch = {
        relation sr(X:elt)
        property sr(X)
    }
    theorem [thm] {
        property [step] X:elt = X
    }
    before act {
        require x = x
    }
    after act {
        ensure x = x
    }
    implement imported {
    }
    isolate iso = this with first
    attribute act.weight = "2"
    <<< member
    int zzz;
    >>>
}
%s
"""
# What the module above declares, by keyword (``field``: a struct's own).
KINDS = set(
    "action after alias attribute axiom before conjecture constructor definition "
    "derived destructor export field function implement import individual interpret "
    "isolate module native object parameter property relation schema theorem type "
    "variant".split()
)


@pytest.fixture
def workspace(tmp_path) -> Path:
    """One protocol whose file instantiates its own modules and another file's."""
    root = Path(os.path.realpath(tmp_path)) / "ws"
    for rel, text in ((MAIN, TEXT), (OTHER, OTHER_TEXT)):
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return root


def _all_rows(root: Path, tier: int, text: str) -> List[Tuple[str, IvySymbol]]:
    result = TieredExtractor().extract(text, str(root / MAIN), force_tier=tier)
    assert result.tier_used == tier, result.errors
    return list(iter_qualified_rows(result.symbols))


def _rows(root: Path, tier: int, text: str = TEXT) -> dict[str, IvySymbol]:
    # A monitor's row has its target's name: leave it out.
    return {
        name: row
        for name, row in _all_rows(root, tier, text)
        if row.decl_keyword not in MONITOR_KEYWORDS
    }


class TestTheRow:
    def test_a_copied_declaration_is_marked_and_on_its_statements_line(self, workspace):
        rows = _rows(workspace, 1)
        marked = {name: row.range[0] for name, row in rows.items() if row.expansion}
        assert marked == COPIED

    @pytest.mark.parametrize(
        "statement",
        [
            "instance e : every(t)",
            "instance e(X:t) : every(t)",
            "instance e(X:t) : every(X)",
            "object e = {\n    instantiate every(t)\n}",
            "module outer(x) = {\n    instance e : every(x)\n}\ninstantiate outer(t)",
        ],
        ids=["named", "indexed", "of a parameter", "in an object", "in a module"],
    )
    def test_a_declaration_of_every_kind_is_marked(self, workspace, statement):
        rows = _all_rows(workspace, 1, EVERY_KIND % statement)
        copied = [(name, row) for name, row in rows if name.startswith("e.")]
        # An indexed copy's individual takes the index, so its row says ``function``.
        keywords = {row.decl_keyword for _name, row in copied}
        assert keywords | {"individual"} == KINDS
        # Only the action Ivy makes of a monitor's body has brackets in its name.
        assert not [n for n, row in copied if row.expansion == ("[" in n)]
        own = {name for name, row in rows if not row.expansion and "[" not in name}
        named = {"t", "mine", "mine.weight", "inner", "every"}
        assert named <= own <= {*named, "outer", "e"}

    @pytest.mark.parametrize("tier", [2, 3])
    def test_a_light_reading_copies_nothing(self, workspace, tier):
        assert not [n for n, row in _rows(workspace, tier).items() if row.expansion]

    def test_the_library_modules_copy_is_marked(self, workspace):
        text = "#lang ivy1.7\ninclude order\ninstance idx : unbounded_sequence\n"
        rows = _rows(workspace, 1, text)
        assert rows["idx.next"].expansion and rows["idx.next"].range[0] == 2

    def test_a_copy_that_no_statement_asks_for_is_not_marked(self, workspace):
        # ``crate[t]`` is made where its name is used, by no ``instance``.
        text = (
            "#lang ivy1.7\ntype t\nmodule box(x) = {\n    type this\n"
            "    relation full(a:this)\n    type rec = struct { fld : x }\n"
            "    action put(a:this)\n}\nautoinstance crate[elt] : box(elt)\n"
            "action use(c:crate[t])\ninstance b : box(t)\n"
        )
        rows = _rows(workspace, 1, text)
        members = ("full", "rec", "fld", "put")
        assert [rows[f"crate[t].{m}"].expansion for m in members] == [False] * 4
        assert [rows[f"b.{m}"].expansion for m in members] == [True] * 4

    def test_a_librarys_own_copy_is_marked(self, tmp_path):
        library = Path(os.path.realpath(tmp_path)) / "lib"
        library.mkdir()
        (library / "shelf.ivy").write_text(
            "#lang ivy1.7\ntype book\nmodule box = {\n    relation full(X:book)\n"
            '    action put(x:book)\n    attribute put.weight = "2"\n}\n'
            "instance crate : box\n"
        )
        path = library.parent / "main.ivy"
        text = "#lang ivy1.7\ninclude shelf\ntype t\n"
        path.write_text(text)
        parser = IvyParserWrapper(lambda name, _from: str(library / f"{name}.ivy"))
        parsed = parser.parse(text, str(path))
        placed = library_declarations(
            parsed.ast, str(path), str(library), lambda name: Path(name).read_text()
        )
        [rows] = placed.values()
        marks = {name: row.expansion for name, row in iter_qualified_rows(rows)}
        assert marks == {
            "book": False,
            "box": False,
            "crate": False,
            "crate.full": True,
            "crate.put": True,
            "crate.put.weight": True,
        }

    def test_a_stored_row_keeps_the_mark_and_one_without_it_is_refused(self, workspace):
        row = _rows(workspace, 1)["v2"].to_dict()
        first = IvySymbol.from_dict(row).children[0]
        assert (first.name, first.expansion) == ("cnt", True)
        del row["children"][0]["expansion"]
        with pytest.raises(KeyError, match="expansion"):
            IvySymbol.from_dict(row)


def _stored(root: Path) -> Any:
    build_stored_graphs(root)
    return stored_graph(root)


@pytest.mark.parametrize(
    "build",
    [
        lambda root: language_server_indexer(root).requirement_graph,
        mcp_build_graph,
        _stored,
    ],
    ids=["the language server's", "the mcp process's", "the stored"],
)
def test_every_builds_node_has_its_rows_mark(workspace, build):
    graph = build(workspace)
    nodes = {n.qualified_name: n for n in graph.actions.values()}
    state = {name for name in COPIED if name.endswith(".cnt")}
    # ``ops.set`` is named by the module's own requirement; no row declares it.
    copied = {*COPIED} - state - {"o.i"}
    assert set(nodes) == {*OWN, *copied, "ops.set"}
    assert {name for name, node in nodes.items() if node.expansion} == copied

    state_vars = {n.qualified_name: n.expansion for n in graph.state_vars.values()}
    assert state_vars == {**dict.fromkeys(state, True), "own": False}


def _hints(root: Path, text: str) -> List[Any]:
    """What a Language Server says of the main file when it is open with *text*."""
    path = root / MAIN
    path.write_text(text)
    indexer = language_server_indexer(root)
    return compute_diagnostics(IvyParserWrapper(), text, str(path), indexer)


class TestTheHints:
    @pytest.fixture
    def hints(self, workspace) -> List[Any]:
        return _hints(workspace, TEXT)

    def test_an_expansion_draws_no_monitor_hint_and_its_module_keeps_one(self, hints):
        lines = [h.range.start.line for h in hints if h.code == "ivy.action.noMonitor"]
        # ``sibling.set``, ``ops.set``, ``ops.get``, ``outer.run`` and ``plain``,
        # each where it is written. ``ops.set`` draws it although its module's monitor
        # constrains it: the hint reads the text, not the graph.
        assert sorted(lines) == [4, 8, 12, 22, 26]

    def test_a_monitor_of_an_expansion_has_a_declaration(self, hints):
        assert not [h for h in hints if h.code == "ivy.monitor.orphanedHook"]

    def test_no_hint_names_an_expansions_state(self, workspace):
        # The module guards ``sent`` and reads ``ro``, by the module's own names.
        text = """#lang ivy1.7
type t
module ops = {
    relation sent(X:t)
    individual ro : t
    action set(x:t) = {
        sent(x) := true;
        last := x
    }
    before set {
        require ~sent(x) & x = ro
    }
}
instance a : ops
instance b : ops
individual last : t
action clear(x:t) = {
    a.sent(x) := false;
    kept := x
}
individual kept : t
individual never : t
"""
        shown = [
            (h.range.start.line, h.code, h.message.split(" is ")[0].split(" with")[0])
            for h in _hints(workspace, text)
            if h.code in ("ivy.action.unguardedWrite", "ivy.state.unusedStateVar")
        ]
        # The file's own state keeps its hints. ``last`` is written by the expansions
        # alone, so the hint stands on its declaration.
        assert sorted(shown) == [
            (15, "ivy.action.unguardedWrite", "State var 'last'"),
            (16, "ivy.action.unguardedWrite", "Action 'clear' writes 'kept'"),
            (
                21,
                "ivy.state.unusedStateVar",
                "State variable 'never' has no reads or writes in the requirement "
                "graph.",
            ),
        ]
