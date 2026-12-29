"""The lexer scan reads a dotted declared name whole, and nests it as Ivy's parser does.

A declaration may write its own name with dots (``relation a.r``). Ivy's parser
(Tier 1) accepts that only after ``relation``, ``function``, ``derived``,
``definition``, ``instance`` and ``schema``: it names the row by the whole name and
nests it under the same-file row that holds the whole prefix, looked up from the
declaring scope outward to the root (``o > a > r`` where the enclosing ``o`` declares
``a``, ``a > r`` where only the root does, else ``a.r`` at the root). The lexer scan
(Tier 2), which reads a file Ivy's parser cannot, named such a row by its first part.
It now reads the whole name: after those six keywords it nests the row as Ivy's parser
does, and inside a module body, where Ivy's parser gives no row, a prefix it does not
find keeps the row in the module's own body. After a keyword Ivy's parser rejects a
dotted name after (``action``, ``type``, ``object`` and the rest), it keeps the whole
name at its own scope, as the regular-expression scan (Tier 3) does. ``instantiate``
and ``interpret``, whose word after the keyword is no declared name, keep reading
their first part.

A dotted ``export`` or ``import`` (``import lower.send``) gives an ``Event`` row that
Ivy's parser places by the same lookup, whatever the kind of the row its prefix names:
an object's, an instance's, an isolate's. The lexer scan nested one only under an object
or module row found from the root; it now places it by that lookup too, once the dotted
declarations are in place.

Each test compares the dotted declaration's or export's own row, by the names of its
parent chain and its own name, never the file's whole tree: the readers differ on other
rows (a schema's body, an instance's members).
"""

import pytest
from lsprotocol.types import SymbolKind

from ivy_lsp.core.parsing.tiered_extractor import TieredExtractor

HEAD = "#lang ivy1.7\ntype t\n"
FILENAME = "dotted_declarations.ivy"
M, E = SymbolKind.Method, SymbolKind.Event

SCHEMA_BODY = " = {\n    type u\n    property u = u\n}"

# Forms Ivy's parser reads: (source, the declaration's text, its row's path), where a
# path is the names of the row's parent chain, outermost first, then its own name.
ACCEPTED = {
    "relation, no prefix declared": ("relation a.r(x:t)", "relation a.r", ("a.r",)),
    "function, no prefix declared": ("function a.f(x:t) : t", "function a.f", ("a.f",)),
    "derived, no prefix declared": ("derived a.e(x:t) = x", "derived a.e", ("a.e",)),
    "schema, no prefix declared": ("schema a.s" + SCHEMA_BODY, "schema a.s", ("a.s",)),
    "instance, no prefix declared": (
        "module m = {\n    individual k : t\n}\ninstance a.b : m",
        "instance a.b",
        ("a.b",),
    ),
    "relation, its prefix object before it": (
        "object a = {}\nrelation a.r(x:t)",
        "relation a.r",
        ("a", "r"),
    ),
    "relation, its prefix object after it": (
        "relation a.r(x:t)\nobject a = {}",
        "relation a.r",
        ("a", "r"),
    ),
    "function, its prefix object before it": (
        "object a = {}\nfunction a.f(x:t) : t",
        "function a.f",
        ("a", "f"),
    ),
    "derived, its prefix object before it": (
        "object a = {}\nderived a.e(x:t) = x",
        "derived a.e",
        ("a", "e"),
    ),
    "schema, its prefix object before it": (
        "object a = {}\nschema a.s" + SCHEMA_BODY,
        "schema a.s",
        ("a", "s"),
    ),
    "instance, its prefix object before it": (
        "object a = {}\nmodule m = {\n    individual k : t\n}\ninstance a.b : m",
        "instance a.b",
        ("a", "b"),
    ),
    "relation, two levels deep": (
        "object a = {\n    object b = {}\n}\nrelation a.b.r(x:t)",
        "relation a.b.r",
        ("a", "b", "r"),
    ),
    "relation, only the first part of its prefix declared": (
        "object a = {}\nrelation a.b.r(x:t)",
        "relation a.b.r",
        ("a.b.r",),
    ),
    "relation under a type prefix": (
        "type a\nrelation a.r(x:t)",
        "relation a.r",
        ("a", "r"),
    ),
    "relation inside an object, no prefix declared": (
        "object o = {\n    relation a.r(x:t)\n}",
        "relation a.r",
        ("a.r",),
    ),
    "relation inside an object that declares the prefix": (
        "object o = {\n    object a = {}\n    relation a.r(x:t)\n}",
        "relation a.r",
        ("o", "a", "r"),
    ),
    "relation inside an object, the prefix declared at the root": (
        "object a = {}\nobject o = {\n    relation a.r(x:t)\n}",
        "relation a.r",
        ("a", "r"),
    ),
    "relation inside an object, the prefix declared there and at the root": (
        "object a = {}\nobject o = {\n    object a = {}\n    relation a.r(x:t)\n}",
        "relation a.r",
        ("o", "a", "r"),
    ),
}

# Forms Ivy's parser does not read, so the lexer scan answers alone.
MODULE_BODIES = {
    "the prefix declared in the module": (
        "module m = {\n    object a = {}\n    relation a.r(x:t)\n}",
        "relation a.r",
        ("m", "a", "r"),
    ),
    "the prefix declared at the root": (
        "object a = {}\nmodule m = {\n    relation a.r(x:t)\n}",
        "relation a.r",
        ("a", "r"),
    ),
    "no prefix declared": (
        "module m = {\n    relation a.r(x:t)\n}",
        "relation a.r",
        ("m", "a.r"),
    ),
    "inside an object in the module, no prefix declared": (
        "module m = {\n    object o = {\n        relation a.r(x:t)\n    }\n}",
        "relation a.r",
        ("m", "a.r"),
    ),
    "inside an object in the module, the prefix declared in that object": (
        "module m = {\n    object o = {\n        object a = {}\n"
        "        relation a.r(x:t)\n    }\n}",
        "relation a.r",
        ("m", "o", "a", "r"),
    ),
    "inside an object in the module, the prefix declared in the module": (
        "module m = {\n    object a = {}\n    object o = {\n"
        "        relation a.r(x:t)\n    }\n}",
        "relation a.r",
        ("m", "a", "r"),
    ),
}

# Forms Ivy's parser rejects: (source, the declaration's text, its row's path, whether
# the regular-expression scan gives the row too).
REJECTED = {
    "action": ("action o.c(x:t)", "action o.c", ("o.c",), True),
    "action, its prefix object declared": (
        "object o = {}\naction o.c(x:t) = {}",
        "action o.c",
        ("o.c",),
        True,
    ),
    "action inside an object that declares the prefix": (
        "object o = {\n    object a = {}\n    action a.c(x:t) = {}\n}",
        "action a.c",
        ("o", "a.c"),
        True,
    ),
    "type": ("type a.u", "type a.u", ("a.u",), True),
    "object": ("object a.b = {\n    individual k : t\n}", "object a.b", ("a.b",), True),
    "module": ("module a.m = {\n    individual k : t\n}", "module a.m", ("a.m",), True),
    "isolate": ("isolate a.iso = this", "isolate a.iso", ("a.iso",), True),
    "individual": ("individual a.i : t", "individual a.i", ("a.i",), True),
    "parameter": ("parameter a.p : t", "parameter a.p", ("a.p",), False),
    "destructor": ("destructor a.d : t", "destructor a.d", ("a.d",), False),
    "alias": ("alias a.al = t", "alias a.al", ("a.al",), False),
    "var": ("var a.v : t", "var a.v", ("a.v",), False),
}

# Keywords whose word after the keyword is no declared name: unchanged.
FIRST_PART_KEPT = {
    "instantiate": (
        "object a = {\n    module b(x) = {\n        individual k : x\n    }\n}\n"
        "instantiate a.b(t)",
        "instantiate a.b",
        ("a",),
    ),
    "interpret": ("interpret a.u -> bv[8]", "interpret a.u", ("a",)),
}

INSTANCE_EXPORTS = "instance lower : m\nimport lower.send\nexport lower.recv"

# Dotted exports and imports Ivy's parser reads: (source, the statement's text, its
# Event row's path). ``m`` is declared nowhere, so Ivy's parser does not expand
# ``lower``.
DOTTED_EXPORTS = {
    "an import under an instance": (
        INSTANCE_EXPORTS,
        "import lower.send",
        ("lower", "send"),
    ),
    "an export under an instance": (
        INSTANCE_EXPORTS,
        "export lower.recv",
        ("lower", "recv"),
    ),
    "an export under an instance of a same-file module": (
        "module m = {\n    action send(x:t)\n}\ninstance lower : m\nexport lower.send",
        "export lower.send",
        ("lower", "send"),
    ),
    "an export under an isolate": (
        "isolate iso = {\n    action b(x:t) = {}\n}\nexport iso.b",
        "export iso.b",
        ("iso", "b"),
    ),
    "inside an object, the prefix declared at the root": (
        "object a = {}\nobject o = {\n    export a.b\n}",
        "export a.b",
        ("a", "b"),
    ),
    "inside an object that declares the prefix": (
        "object o = {\n    object a = {}\n    export a.b\n}",
        "export a.b",
        ("o", "a", "b"),
    ),
    "inside an object, no prefix declared": (
        "object o = {\n    export a.b\n}",
        "export a.b",
        ("a.b",),
    ),
    "under an instance a dotted declaration moved out of an object": (
        "object a = {}\nobject o = {\n    instance a.b : m\n}\nexport a.b.send",
        "export a.b.send",
        ("a", "b", "send"),
    ),
    "an object wins over a type of one name": (
        "type a\nobject a = {}\nexport a.b",
        "export a.b",
        ("a", "b"),
    ),
}

# Dotted exports in a module body, where Ivy's parser gives no row: the lexer scan's
# own.
DOTTED_EXPORTS_IN_MODULE_BODIES = {
    "no prefix declared": (
        "module m = {\n    export a.b\n}",
        "export a.b",
        ("m", "a.b"),
    ),
    "inside an object in the module, no prefix declared": (
        "module m = {\n    object o = {\n        export a.b\n    }\n}",
        "export a.b",
        ("m", "a.b"),
    ),
}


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


def _lower(source, tier):
    result = TieredExtractor().extract(source, FILENAME, force_tier=tier)
    assert result.tier_used == tier
    return result.symbols


def _walk(symbols, path=(), parent=None):
    """Yield ``(path, symbol, parent symbol)`` for every row, children included."""
    for sym in symbols:
        here = path + (sym.name,)
        yield here, sym, parent
        yield from _walk(sym.children, here, sym)


def _declared_on(symbols, line):
    """The rows declared on 0-based *line*: those whose parent is on another line.

    Ivy's parser puts an instance's members on the instance's line, under its row.
    """
    return [
        (here, sym, parent)
        for here, sym, parent in _walk(symbols)
        if sym.range[0] == line and (parent is None or parent.range[0] != line)
    ]


def _paths_on(symbols, line, kind=None):
    """The sorted paths of the rows declared on 0-based *line*, of *kind* when given."""
    return sorted(
        here
        for here, sym, _ in _declared_on(symbols, line)
        if kind is None or sym.kind == kind
    )


def _parent_of(symbols, line):
    """The row holding the one row declared on 0-based *line*, or None at the root."""
    found = _declared_on(symbols, line)
    assert len(found) == 1, found
    return found[0][2]


class TestTheControl:
    """Ivy's parser, the control the lexer scan is compared with (unchanged)."""

    @pytest.mark.parametrize("form", sorted(ACCEPTED))
    def test_ivys_parser_names_and_nests_the_row(self, form):
        body, text, path = ACCEPTED[form]
        source = _source(body)
        assert _paths_on(_tier1(source), _line(source, text)) == [path]

    def test_the_control_refuses_a_source_ivys_parser_rejects(self):
        with pytest.raises(AssertionError, match="Ivy's parser did not read"):
            _tier1(_source("action o.c(x:t)"))

    def test_ivys_parser_nests_under_the_object_not_the_type_of_one_name(self):
        source = _source("type a\nobject a = {}\nrelation a.r(x:t)")
        parent = _parent_of(_tier1(source), _line(source, "relation a.r"))
        assert parent is not None
        assert (parent.name, parent.kind) == ("a", SymbolKind.Module)


class TestTheLexerScanNestsAsIvysParserDoes:
    """After a keyword Ivy's parser accepts a dotted name after, its parser's row."""

    @pytest.mark.parametrize("form", sorted(ACCEPTED))
    def test_the_row_is_ivys_parsers(self, form):
        body, text, path = ACCEPTED[form]
        source = _source(body)
        line = _line(source, text)
        assert _paths_on(_lower(source, 2), line) == _paths_on(_tier1(source), line)
        assert _paths_on(_lower(source, 2), line) == [path]

    def test_an_object_wins_over_a_type_of_one_name(self):
        source = _source("type a\nobject a = {}\nrelation a.r(x:t)")
        parent = _parent_of(_lower(source, 2), _line(source, "relation a.r"))
        assert parent is not None
        assert (parent.name, parent.kind) == ("a", SymbolKind.Module)

    def test_a_definition_is_named_by_its_own_name(self):
        source = _source("object a = {}\ndefinition a.d(x:t) = x")
        assert _paths_on(_lower(source, 2), _line(source, "definition a.d")) == [
            ("a", "d")
        ]

    @pytest.mark.parametrize("form", sorted(MODULE_BODIES))
    def test_in_a_module_body(self, form):
        body, text, path = MODULE_BODIES[form]
        source = _source(body)
        assert _paths_on(_lower(source, 2), _line(source, text)) == [path]


class TestTheLexerScanKeepsARejectedFormWhole:
    """After a keyword Ivy's parser rejects a dotted name after: the whole name."""

    @pytest.mark.parametrize("form", sorted(REJECTED))
    def test_the_whole_name_at_its_own_scope(self, form):
        body, text, path, _ = REJECTED[form]
        source = _source(body)
        assert _paths_on(_lower(source, 2), _line(source, text)) == [path]

    @pytest.mark.parametrize(
        "form", sorted(form for form, case in REJECTED.items() if case[3])
    )
    def test_the_name_is_the_regular_expression_scans(self, form):
        body, text, path, _ = REJECTED[form]
        source = _source(body)
        line = _line(source, text)
        assert [p[-1] for p in _paths_on(_lower(source, 3), line)] == [path[-1]]

    def test_a_dotted_object_opens_its_scope_under_its_row(self):
        source = _source(REJECTED["object"][0])
        assert _paths_on(_lower(source, 2), _line(source, "individual k")) == [
            ("a.b", "k")
        ]

    def test_an_export_actions_method_row_keeps_the_whole_name(self):
        source = _source("object a = {}\nexport action a.b(x:t)")
        line = _line(source, "export action")
        rows = _lower(source, 2)
        assert _paths_on(rows, line, M) == [("a.b",)]
        assert _paths_on(rows, line, E) == [("a", "b")]


class TestADottedExportIsPlacedByTheSameLookup:
    """A dotted export's or import's Event row nests where Ivy's parser nests it."""

    @pytest.mark.parametrize("form", sorted(DOTTED_EXPORTS))
    def test_ivys_parser_places_the_row(self, form):
        body, text, path = DOTTED_EXPORTS[form]
        source = _source(body)
        assert _paths_on(_tier1(source), _line(source, text), E) == [path]

    @pytest.mark.parametrize("form", sorted(DOTTED_EXPORTS))
    def test_the_row_is_ivys_parsers(self, form):
        body, text, path = DOTTED_EXPORTS[form]
        source = _source(body)
        line = _line(source, text)
        assert _paths_on(_lower(source, 2), line, E) == _paths_on(
            _tier1(source), line, E
        )
        assert _paths_on(_lower(source, 2), line, E) == [path]

    @pytest.mark.parametrize("form", sorted(DOTTED_EXPORTS_IN_MODULE_BODIES))
    def test_ivys_parser_gives_no_row_in_a_module_body(self, form):
        body, text, _ = DOTTED_EXPORTS_IN_MODULE_BODIES[form]
        source = _source(body)
        assert _paths_on(_tier1(source), _line(source, text), E) == []

    @pytest.mark.parametrize("form", sorted(DOTTED_EXPORTS_IN_MODULE_BODIES))
    def test_in_a_module_body(self, form):
        body, text, path = DOTTED_EXPORTS_IN_MODULE_BODIES[form]
        source = _source(body)
        assert _paths_on(_lower(source, 2), _line(source, text), E) == [path]

    @pytest.mark.parametrize("tier", [1, 2])
    def test_the_instance_row_holding_it_stays_a_variable(self, tier):
        source = _source(INSTANCE_EXPORTS)
        rows = _tier1(source) if tier == 1 else _lower(source, 2)
        parent = _parent_of(rows, _line(source, "import lower.send"))
        assert parent is not None
        assert (parent.name, parent.kind) == ("lower", SymbolKind.Variable)


class TestUnchanged:
    """Rows whose name is not a dotted declared name read as they did."""

    @pytest.mark.parametrize("form", sorted(FIRST_PART_KEPT))
    def test_the_first_part_is_kept(self, form):
        body, text, path = FIRST_PART_KEPT[form]
        source = _source(body)
        assert _paths_on(_lower(source, 2), _line(source, text)) == [path]

    def test_an_instance_in_the_same_file_as_an_instantiate_reads_its_whole_name(self):
        source = _source(
            "module m = {\n    individual k : t\n}\ninstance a.b : m\ninstantiate m"
        )
        rows = _lower(source, 2)
        assert _paths_on(rows, _line(source, "instance a.b")) == [("a.b",)]
        assert _paths_on(rows, _line(source, "instantiate m")) == [("m",)]

    @pytest.mark.parametrize(
        "body, text, path",
        [
            ("individual y : t\nproperty [p] y = y", "property [p]", ("p",)),
            ("object o = {\n    type this\n}", "type this", ("o", "this")),
            (
                "object o = {\n    action c = {}\n}\nafter o.c {\n}",
                "after o.c",
                ("o.c",),
            ),
            ("relation r(x:t)", "relation r", ("r",)),
            ("action f(x:t)", "action f", ("f",)),
            ("object o = {}", "object o", ("o",)),
            ("type u", "type u", ("u",)),
        ],
    )
    def test_other_rows(self, body, text, path):
        source = _source(body)
        assert _paths_on(_lower(source, 2), _line(source, text)) == [path]
