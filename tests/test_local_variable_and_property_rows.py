"""The lexer scan gives a local variable no row, and names a property by its label.

A ``var`` inside the body of an action (an ``export`` action's included), a monitor
(``before``, ``after``, ``around``) or an ``implement`` is a local variable: it lives
for one call and declares nothing, and Ivy's parser (Tier 1) gives it no row. The
lexer scan (Tier 2), which reads a file Ivy's parser cannot, gave it a Variable row;
it now gives none. A ``var`` at declaration level (the file's root, an object's, an
isolate's or a module's body) keeps its row, as Ivy's parser gives one; an action
declared with no body opens none.

``invariant`` and ``theorem`` read a ``[label]`` as ``property``, ``axiom`` and
``conjecture`` do. An unlabelled ``property``, ``axiom``, ``conjecture`` or
``invariant`` gives no row, where the scan named it by its formula's first name and
Ivy's parser names it by its own counter (``invar13``). A ``theorem`` written without
a label is written with its name (``theorem y = y``), which both readings give.
"""

import pytest
from lsprotocol.types import SymbolKind

from ivy_lsp.core.parsing.tiered_extractor import TieredExtractor

HEAD = "#lang ivy1.7\ntype t\n"
FILENAME = "local_variables.ivy"
OBJECT_O = "object o = {\n    action c(x:t)\n}\n"

# A local variable in each kind of body Ivy's parser reads: (source, its line's text).
LOCALS = {
    "an action": ("action f = {\n    var v : t;\n    v := v\n}", "var v"),
    "an action with parameters and a return": (
        "action f(x:t) returns (y:t) = {\n    var v : t;\n    y := x\n}",
        "var v",
    ),
    "an action whose header runs over two lines": (
        "action f(x:t,\n    y:t) returns (z:t) = {\n    var v : t;\n    z := x\n}",
        "var v",
    ),
    "an export action": (
        "export action f(x:t) = {\n    var v : t;\n    v := x\n}",
        "var v",
    ),
    "an after": (OBJECT_O + "after o.c {\n    var v : t;\n    v := x\n}", "var v"),
    "an after init": (
        "individual y:t\nafter init {\n    var v : t;\n    v := y\n}",
        "var v",
    ),
    "a before": (OBJECT_O + "before o.c {\n    var v : t;\n    v := x\n}", "var v"),
    "a before with parameters": (
        OBJECT_O + "before o.c(x:t) {\n    var v : t;\n    v := x\n}",
        "var v",
    ),
    "an around": (
        OBJECT_O + "around o.c {\n    var v : t;\n    ...\n    v := x\n}",
        "var v",
    ),
    "an implement": (
        OBJECT_O + "implement o.c {\n    var v : t;\n    v := x\n}",
        "var v",
    ),
    "an implement with parameters": (
        OBJECT_O + "implement o.c(x:t) {\n    var v : t;\n    v := x\n}",
        "var v",
    ),
    "an action in an object": (
        "object o = {\n    action f = {\n        var v : t;\n        v := v\n    }\n}",
        "var v",
    ),
    "an action in a module": (
        "module m = {\n    action f = {\n        var v : t;\n        v := v\n    }\n}\n"
        "instance i : m",
        "var v",
    ),
    "after a block nested in the body": (
        "action f(x:t) = {\n    if x = x {\n        var u : t;\n"
        "        u := x\n    };\n"
        "    var v : t;\n    v := x\n}",
        "var v",
    ),
    "a local given its value": (
        "action f(x:t) = {\n    var v := x;\n    v := x\n}",
        "var v",
    ),
}

# A local variable in a form Ivy's parser rejects, so only the lexer scan reads it.
LOCALS_THE_PARSER_REJECTS = {
    "an action body opened without '='": (
        "action f(x:t) {\n    var v : t;\n    v := x\n}",
        "var v",
    ),
    "a local written with dots": (
        "action f = {\n    var a.v : t;\n    a.v := a.v\n}",
        "var a.v",
    ),
}

# A state variable, which keeps its row: (source, its line's text, its row's path).
STATE_VARIABLES = {
    "at the root": ("var v : t", "var v", ("v",)),
    "in an object": ("object o = {\n    var v : t\n}", "var v", ("o", "v")),
    "in an isolate": ("isolate iso = {\n    var v : t\n}", "var v", ("v",)),
    "after an action declared with no body": (
        "action c(x:t)\nobject o = {\n    var v : t\n}",
        "var v",
        ("o", "v"),
    ),
    "after an import action": (
        "import action c(x:t)\nobject o = {\n    var v : t\n}",
        "var v",
        ("o", "v"),
    ),
    "after a monitor's body": (
        "individual y:t\nafter init {\n    y := y\n}\nvar v : t",
        "var v",
        ("v",),
    ),
    "after an action's body in an object": (
        "object o = {\n    action f = {\n        var u : t;\n        u := u\n    }\n"
        "    var v : t\n}",
        "var v",
        ("o", "v"),
    ),
}

# Labelled statements: (source, its line's text, the label).
LABELLED = {
    "invariant": ("individual y:t\ninvariant [inv1] y = y", "invariant", "inv1"),
    "theorem": ("individual y:t\ntheorem [th1] y = y", "theorem", "th1"),
}

# Unlabelled statements: (source, its line's text, the formula's first name).
UNLABELLED = {
    "property": ("individual y:t\nproperty y = y", "property", "y"),
    "axiom": ("individual y:t\naxiom y = y", "axiom", "y"),
    "conjecture": ("individual y:t\nconjecture y = y", "conjecture", "y"),
    "invariant": ("individual y:t\ninvariant y = y", "invariant", "y"),
}


# How a line declaring an action, a monitor or an ``implement`` starts.
_BODY_DECLARATIONS = (
    "action ",
    "export action ",
    "after ",
    "before ",
    "around ",
    "implement ",
)


def _source(body):
    return HEAD + body + "\n"


def _line(source, text):
    """The 0-based line of the first source line that holds *text*."""
    return next(i for i, line in enumerate(source.split("\n")) if text in line)


def _tier1(source):
    """Ivy's parser's rows, refusing a source Ivy's parser did not read."""
    result = TieredExtractor().extract(source, FILENAME, force_tier=1)
    assert (
        result.tier_used == 1 and result.ast is not None
    ), "Ivy's parser did not read this source"
    return result.symbols


def _lexer_scan(source):
    result = TieredExtractor().extract(source, FILENAME, force_tier=2)
    assert result.tier_used == 2
    return result.symbols


def _walk(symbols, path=()):
    """Yield ``(path, symbol)`` for every row, children included."""
    for sym in symbols:
        here = path + (sym.name,)
        yield here, sym
        yield from _walk(sym.children, here)


def _on(symbols, line, kind=None):
    """The sorted paths of the rows on 0-based *line*, of *kind* when given."""
    return sorted(
        here
        for here, sym in _walk(symbols)
        if sym.range[0] == line and (kind is None or sym.kind == kind)
    )


def _cases(table):
    return pytest.mark.parametrize("form", sorted(table))


class TestTheControl:
    """Ivy's parser, the control the lexer scan is compared with (unchanged)."""

    @_cases(LOCALS)
    def test_ivys_parser_gives_a_local_variable_no_row(self, form):
        body, text = LOCALS[form]
        source = _source(body)
        assert _on(_tier1(source), _line(source, text)) == []

    @_cases(STATE_VARIABLES)
    def test_ivys_parser_gives_a_state_variable_its_row(self, form):
        body, text, path = STATE_VARIABLES[form]
        source = _source(body)
        rows = _on(_tier1(source), _line(source, text), SymbolKind.Variable)
        assert [row[-1] for row in rows] == [path[-1]]

    @_cases(UNLABELLED)
    def test_ivys_parser_names_an_unlabelled_statement_by_its_counter(self, form):
        body, text, first_name = UNLABELLED[form]
        source = _source(body)
        rows = _on(_tier1(source), _line(source, text), SymbolKind.Property)
        assert len(rows) == 1
        assert rows[0][-1] != first_name

    def test_the_control_refuses_a_source_ivys_parser_rejects(self):
        with pytest.raises(AssertionError, match="Ivy's parser did not read"):
            _tier1(_source(LOCALS_THE_PARSER_REJECTS["a local written with dots"][0]))


class TestALocalVariableGetsNoRow:
    """A ``var`` in an action's, a monitor's or an ``implement``'s body: no row."""

    @_cases(LOCALS)
    def test_no_row_as_ivys_parser_gives_none(self, form):
        body, text = LOCALS[form]
        source = _source(body)
        line = _line(source, text)
        assert _on(_lexer_scan(source), line) == _on(_tier1(source), line) == []

    @_cases(LOCALS_THE_PARSER_REJECTS)
    def test_no_row_where_ivys_parser_cannot_read_the_file(self, form):
        body, text = LOCALS_THE_PARSER_REJECTS[form]
        source = _source(body)
        assert _on(_lexer_scan(source), _line(source, text)) == []

    @_cases(LOCALS)
    def test_the_declaration_whose_body_holds_it_keeps_its_row(self, form):
        body, text = LOCALS[form]
        source = _source(body)
        lines = source.split("\n")
        declaration = max(
            i
            for i in range(_line(source, text))
            if lines[i].lstrip().startswith(_BODY_DECLARATIONS)
        )
        assert _on(_lexer_scan(source), declaration) != []


class TestAStateVariableKeepsItsRow:
    """A ``var`` at declaration level keeps its row, as Ivy's parser gives one."""

    @_cases(STATE_VARIABLES)
    def test_its_row(self, form):
        body, text, path = STATE_VARIABLES[form]
        source = _source(body)
        assert _on(_lexer_scan(source), _line(source, text), SymbolKind.Variable) == [
            path
        ]

    def test_in_a_module_body_its_row_is_as_before(self):
        source = _source("module m = {\n    var v : t\n}")
        assert _on(_lexer_scan(source), _line(source, "var v")) == [("m", "v")]


class TestThePropertyFamily:
    """A labelled statement is named by its label; an unlabelled one gives no row."""

    @_cases(LABELLED)
    def test_a_label_names_the_row_as_ivys_parser_does(self, form):
        body, text, label = LABELLED[form]
        source = _source(body)
        line = _line(source, text)
        rows = _on(_lexer_scan(source), line, SymbolKind.Property)
        assert rows == _on(_tier1(source), line, SymbolKind.Property) == [(label,)]

    @_cases(UNLABELLED)
    def test_an_unlabelled_statement_gives_no_row(self, form):
        body, text, _ = UNLABELLED[form]
        source = _source(body)
        assert _on(_lexer_scan(source), _line(source, text)) == []

    def test_an_unlabelled_statement_with_a_dotted_formula_gives_no_row(self):
        source = _source("invariant x.y(V) -> x.y(V)")
        assert _on(_lexer_scan(source), _line(source, "invariant")) == []

    def test_a_theorem_written_with_its_name_keeps_it_as_ivys_parser_does(self):
        source = _source("individual y:t\ntheorem y = y")
        line = _line(source, "theorem")
        rows = _on(_lexer_scan(source), line, SymbolKind.Property)
        assert rows == _on(_tier1(source), line, SymbolKind.Property) == [("y",)]
