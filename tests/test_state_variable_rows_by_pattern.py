"""The regular-expression tier gives a ``var`` and a ``parameter`` a row.

It gives the rows the lexer scan gives: one for each declaration outside a body of
statements, whatever object, module or ``specification`` block holds it, and none for a
``var`` inside an action's or a monitor's body, which is a local variable. A keyword
followed by several names after commas gives each name a row, on every tier.
"""

from __future__ import annotations

import pytest

from ivy_lsp.core.parsing.symbol_to_model import populate_model_from_symbols
from ivy_lsp.core.parsing.tiered_extractor import TieredExtractor
from ivy_lsp.core.semantic.model import SemanticModel
from ivy_lsp.core.semantic.nodes import SymbolNode

pytestmark = pytest.mark.unit

FILENAME = "/w/state_rows.ivy"
HEAD = "#lang ivy1.7\ntype t\nobject ip = {\n    type addr\n}\n"

# Each text below HEAD, and the names of the state it declares.
DECLARED = {
    "at the top level": (
        "var v : t\nparameter p : ip.addr\nparameter on : bool = true\nvar bare\n",
        ["bare", "on", "p", "v"],
    ),
    "in an object, a module and a specification": (
        "isolate i = {\n    var a : t\n    specification {\n        var b : t\n    }\n"
        "}\nmodule m(q) = {\n    var c : t\n}\n",
        ["a", "b", "c"],
    ),
    "in an action's body": (
        "action go = {\n    var x : t;\n    if true {\n        var y : t;\n    }\n}\n"
        "var after_it : t\n",
        ["after_it"],
    ),
    "in a monitor that states the action's return again": (
        "action go(x:t) returns (r:t)\nafter go(x:t) returns (r:t) {\n"
        "    var y : t;\n}\n",
        [],
    ),
    "in an action's body with no = before it": (
        "action go(x:t) {\n    var y : t;\n}\nvar after_it : t\n",
        ["after_it"],
    ),
    "in a body being typed": ("var z : t\nafter init {\n    var y : t;\n", ["z"]),
    "after an action with no body": (
        "object o = {\n    action go(x:t)\n}\nobject u = {\n    var kept : t\n}\n",
        ["kept"],
    ),
}


def _state_rows(source: str, tier: int) -> dict[str, tuple]:
    """Each ``var`` and ``parameter`` row of one tier, by its last name."""
    rows = {}

    def collect(symbols) -> None:
        for symbol in symbols:
            if symbol.decl_keyword in ("var", "parameter"):
                rows[symbol.name] = (symbol.kind, symbol.decl_keyword, symbol.range)
            collect(symbol.children)

    collect(TieredExtractor().extract(source, FILENAME, force_tier=tier).symbols)
    return rows


@pytest.mark.parametrize("shape", list(DECLARED))
def test_the_pattern_gives_the_lexer_scans_rows(shape):
    text, want = DECLARED[shape]
    rows = _state_rows(HEAD + text, 3)
    assert sorted(rows) == want
    assert rows == _state_rows(HEAD + text, 2)


def test_a_row_becomes_a_state_variable_with_its_whole_sort():
    result = TieredExtractor().extract(
        HEAD + "parameter p : ip.addr\nvar v : t\n", FILENAME, force_tier=3
    )
    model = SemanticModel()
    populate_model_from_symbols(model, result.symbols, FILENAME, result.tier_used)
    rows = {n.name: n for n in model.get_nodes_by_type(SymbolNode)}
    assert {name: (rows[name].kind, rows[name].sort_name) for name in "pv"} == {
        "p": ("individual", "ip.addr"),
        "v": ("individual", "t"),
    }


# A declaration below HEAD, and each name it declares with its row's keyword, its line
# below HEAD, and the detail the pattern reads for it.
LISTED = {
    "individual a, b : ip.addr\n": [
        ("a", "individual", 0, "individual"),
        ("b", "individual", 0, ": ip.addr"),
    ],
    "var a : t,\n    b : ip.addr\n": [
        ("a", "var", 0, ": t"),
        ("b", "var", 1, ": ip.addr"),
    ],
    "relation r(X:t, Y:t), s  # , c\n": [
        ("r", "relation", 0, "(X:t, Y:t)"),
        ("s", "relation", 0, "relation"),
    ],
    "relation r(X:t) = forall Y, Z. Y = X & Z = X, s(X:t)\nindividual a : t\n": [
        ("r", "derived", 0, "(X:t)"),
        ("s", "relation", 0, "(X:t)"),
        ("a", "individual", 1, ": t"),
    ],
    "function f(X:t) : t, g(X:t) : t = X, h(X:t) : ip.addr\n": [
        ("f", "function", 0, "(X:t) : t"),
        ("g", "derived", 0, "(X:t) : t"),
        ("h", "function", 0, "(X:t) : ip.addr"),
    ],
}


def _listed_rows(source: str, tier: int) -> list[tuple]:
    """Each row below HEAD of one tier, in the order of its text."""
    result = TieredExtractor().extract(HEAD + source, FILENAME, force_tier=tier)
    assert result.tier_used == tier, result.errors
    first = HEAD.count("\n")
    rows = [
        (row.range[0] - first, row.name, row.decl_keyword, row.detail)
        for row in result.symbols
        if row.range[0] >= first
    ]
    return [(name, word, line, text) for line, name, word, text in sorted(rows)]


@pytest.mark.parametrize("source", list(LISTED))
def test_every_name_of_a_list_has_a_row(source):
    assert _listed_rows(source, 3) == LISTED[source]


@pytest.mark.parametrize("tier", [1, 2])
@pytest.mark.parametrize("source", list(LISTED))
def test_the_parser_and_the_lexer_scan_name_the_same_ones(source, tier):
    rows = [row[:3] for row in _listed_rows(source, tier)]
    assert rows == [row[:3] for row in LISTED[source]]


# A list of which each name states its own arguments and sort, and what the model
# holds of each: its parameters, its sort and its return sort.
LISTED_SIGNATURES = {
    "relation r(X:t), s(Y:ip.addr), p": [
        ("r", ["X:t"], None, None),
        ("s", ["Y:ip.addr"], None, None),
        ("p", [], None, None),
    ],
    "individual a : t, b : ip.addr": [
        ("a", [], "t", None),
        ("b", [], "ip.addr", None),
    ],
    "function f(X:t) : t, g(X:t,Y:t) : ip.addr, h(X:t) : t = X": [
        ("f", ["X:t"], None, "t"),
        ("g", ["X:t", "Y:t"], None, "ip.addr"),
        ("h", ["X:t"], None, "t"),
    ],
    "var a : t, b : ip.addr": [("a", [], "t", None), ("b", [], "ip.addr", None)],
    # What follows on the line, a bracket of its own or not, is no part of the name's.
    "relation r, s(X:t), w(Z:t,\n    Y:t)": [("s", ["X:t"], None, None)],
}


@pytest.mark.parametrize("tier", [2, 3])
@pytest.mark.parametrize("comma", [", ", ",\n    ", ",  # one, more\n    "])
@pytest.mark.parametrize("declaration", list(LISTED_SIGNATURES))
def test_the_model_holds_the_arguments_and_the_sort_of_each_name(
    declaration, comma, tier
):
    source = f"{HEAD}{declaration.replace(', ', comma)}\n"
    result = TieredExtractor().extract(source, FILENAME, force_tier=tier)
    model = SemanticModel()
    populate_model_from_symbols(model, result.symbols, FILENAME, result.tier_used)
    held = {
        node.name: (node.name, node.params, node.sort_name, node.return_sort)
        for node in model.get_nodes_by_type(SymbolNode)
    }
    want = LISTED_SIGNATURES[declaration]
    assert [held[name] for name, *_ in want] == want


@pytest.mark.parametrize("tier", [2, 3])
@pytest.mark.parametrize(
    "source",
    [
        # A comma in a body, in a comment or in the next declaration parts no names.
        "relation r(X:t) = p(X, y) & forall Y, Z. q(Y,Z)\n",
        "relation r  # , b\n",
        "relation r\naction go(x:t, y:t)\n",
        "relation r,\naction go(x:t)\n",
        "relation r = q\ndelegate c, d\n",
        "relation r = q\nconcept c(X,Y) = X, d(X) = X\n",
        "relation r = q\nprogress c, d\n",
        "relation r = q\nupdate c, d from c, d\n",
        "relation r = q\nautoinstance c : m, d : m\n",
        "relation r,\nspecification {\n}\n",
        "relation r,\nprivate c\n",
        "relation r,\nexplicit property x\n",
        "relation r,\nmethod go(x:t)\n",
        "relation r,\nassert c -> d\n",
        "relation r,\nexecute go before go\n",
        # Ivy refuses a list there.
        "type r, b\n",
        "parameter r : t, b : t\n",
    ],
)
def test_no_other_comma_adds_a_name(source, tier):
    names = {name for name, _word, _line, _text in _listed_rows(source, tier)}
    assert names - {"go"} == {"r"}
