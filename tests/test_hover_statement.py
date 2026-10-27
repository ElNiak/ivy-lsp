"""Hover reads a declaration's statement once, whichever reading made its row.

The lexer scan gives every row the source line its declaration starts on as its detail,
and Ivy's parser gives a monitor's, an ``implement``'s and an attribute's row their
statement (``after o.c``, ``attribute n = v``). Hover reads such a detail as the
statement itself, without a keyword and the name written before it:
``type c = {red, blue}``, never ``type c c = {red, blue}``; ``after o.c``, never
``action o.c after o.c {``. The statement ends before a ``#`` comment; an object's,
module's, isolate's, action's or monitor's statement ends before its body opens; a
declaration that continues on the next line reads its first line and `` …``. Every
other row reads the keyword its declaration is written with, its name and its detail
(``relation r(X:t)``, ``instance i``); an action, an export and an import read as
before.
"""

import pytest
from lsprotocol.types import SymbolKind

from ivy_lsp.core.parsing.ast_to_symbols import ast_to_symbols
from ivy_lsp.core.parsing.parser_session import IvyParserWrapper
from ivy_lsp.core.parsing.symbols import IvySymbol
from ivy_lsp.core.parsing.tiered_extractor import TieredExtractor
from ivy_lsp.lsp.navigation.hover import format_hover_content

HEAD = "#lang ivy1.7\ntype t\n"
FILENAME = "hover_statement.ivy"
LEXER_SCAN, REGULAR_EXPRESSION_SCAN = 2, 3

OBJECT_O = "object o = {\n    action c(x:t)\n}\n"
AROUND = (
    "individual z:t\n"
    + OBJECT_O
    + "around o.c(x:t) {\n    z := x;\n    ...\n    z := x\n}"
)


def _parser_rows(body):
    source = HEAD + body + "\n"
    result = IvyParserWrapper().parse(source, FILENAME)
    assert result.success, f"Parse failed: {result.errors}"
    return ast_to_symbols(result.ast, FILENAME, source)


def _scan_rows(body, tier):
    result = TieredExtractor().extract(HEAD + body + "\n", FILENAME, force_tier=tier)
    assert result.tier_used == tier
    return result.symbols


def _walk(rows):
    for row in rows:
        yield row
        yield from _walk(row.children)


def _hovers(rows):
    """The signature line of every row below the header's ``type t``, sorted.

    Ivy's parser's rows named by its own counter (``o_c[after3]``) are left out.
    """
    return sorted(
        format_hover_content(row).split("\n")[1]
        for row in _walk(rows)
        if row.range[0] > 1 and "[" not in row.name
    )


# The lexer scan: (body, every row's hover).
LEXER_SCAN_STATEMENTS = {
    "a bare type": ("type u", ["type u"]),
    "an enum": ("type c = {red, blue}", ["type c = {red, blue}"]),
    "an individual": ("individual y:t", ["individual y:t"]),
    "a relation": ("relation r(X:t)", ["relation r(X:t)"]),
    "a function": ("function f(X:t) : t", ["function f(X:t) : t"]),
    "an object": (
        "object o = {\n    individual z:t\n}",
        ["individual z:t", "object o"],
    ),
    "a module and an instance": (
        "module m = {\n    individual z:t\n}\ninstance i : m",
        ["individual z:t", "instance i : m", "module m"],
    ),
    "an isolate": (
        "isolate iso = {\n    individual w:t\n}",
        ["individual w:t", "isolate iso"],
    ),
    "labelled formulas": (
        "individual y:t\naxiom [ax1] y = y\nproperty [p1] y = y",
        ["axiom [ax1] y = y", "individual y:t", "property [p1] y = y"],
    ),
    "a parameter": ("parameter p : t", ["parameter p : t"]),
    "a definition": ("definition g(X:t) = X", ["definition g(X:t) = X"]),
    "an alias": ("alias a = t", ["alias a = t"]),
    "an interpretation": ("interpret t -> bv[8]", ["interpret t -> bv[8]"]),
    "a local in an action body": (
        "individual y:t\naction a = {\n    var x : t;\n    x := y\n}",
        ["action a", "individual y:t"],
    ),
    "a state variable": ("var w : t", ["var w : t"]),
    "monitors": (
        OBJECT_O + "after o.c {\n}\nbefore o.c {\n}",
        ["action c(x:t)", "after o.c", "before o.c", "object o"],
    ),
    "an implement": (
        OBJECT_O + "implement o.c {\n}",
        ["action c(x:t)", "implement o.c", "object o"],
    ),
    "an after init": (
        "individual y:t\nafter init {\n    y := y\n}",
        ["after init", "individual y:t"],
    ),
    "an around": (
        AROUND,
        ["action c(x:t)", "around o.c(x:t)", "individual z:t", "object o"],
    ),
    "a trusted isolate": ("trusted isolate iso = this", ["trusted isolate iso = this"]),
    "an explicit axiom": (
        "individual y:t\nexplicit axiom [ax2] y = y",
        ["explicit axiom [ax2] y = y", "individual y:t"],
    ),
    "an attribute": ("attribute radix=16", ["attribute radix=16"]),
    "a comment after code": ("individual y:t  # the y", ["individual y:t"]),
    "a comment where a monitor's body opens": (
        OBJECT_O + "around o.c {# a note\n    ...\n}",
        ["action c(x:t)", "around o.c", "object o"],
    ),
    "a continued relation": ("relation r(X:t,\n    Y:t)", ["relation r(X:t, …"]),
    "a continued enum": ("type c = {red,\n    blue}", ["type c = {red, …"]),
    "a continued monitor": (
        "object o = {\n    action c(x:t,y:t)\n}\nafter o.c(x:t,\n    y:t) {\n}",
        ["action c(x:t, y:t)", "after o.c(x:t, …", "object o"],
    ),
    "an object extension": (
        "object quic_frame = {\n    individual z:t\n}\n"
        "object quic_frame = { ...\n    individual w:t\n}",
        ["individual w:t", "individual z:t", "object quic_frame", "object quic_frame"],
    ),
    "an object with an empty body": ("object fildes = {}", ["object fildes"]),
    "a struct": ("type s = struct {\n    f : t\n}", ["type s = struct"]),
    "a struct named this in an object": (
        "object m = {\n    type this = struct {\n        f : t\n    }\n}",
        ["object m", "type this = struct"],
    ),
    "a continued action": (
        "import action show(src:t,\n    dst:t)",
        ["action show(src:t, …", "import show"],
    ),
}

# Rows that read as before: a one-line action keeps its parameter lists as Ivy's
# parser writes them, and an export or import keeps its statement.
LEXER_SCAN_UNCHANGED = {
    "one-line actions": (
        "action b(host:t,src:t, dst:t)\naction a(x:t) returns (r:t) = {\n    r := x\n}",
        ["action a(x:t) returns (r:t)", "action b(host:t, src:t, dst:t)"],
    ),
    "an export action": ("export action h(x:t)", ["action h(x:t)", "export h"]),
}

# Ivy's parser: a monitor's, an implement's and an attribute's row read their statement.
PARSER_STATEMENTS = {
    "monitors": (
        OBJECT_O + "after o.c {\n}\nbefore o.c {\n}",
        ["action c(x:t)", "after o.c", "before o.c", "object o"],
    ),
    "an implement": (
        OBJECT_O + "implement o.c {\n}",
        ["action c(x:t)", "implement o.c", "object o"],
    ),
    "an after init": (
        "individual y:t\nafter init {\n    y := y\n}",
        ["after init", "individual y : t"],
    ),
    # Ivy's parser reads an around as a before half and an after half, each a row on
    # the around's line.
    "an around": (
        AROUND,
        ["action c(x:t)", "after o.c", "before o.c", "individual z : t", "object o"],
    ),
    "an attribute": ("attribute radix=16", ["attribute radix = 16"]),
}

# Ivy's parser: every other row reads its declaration keyword; a relation drops the
# ``: bool`` Ivy's parser writes after it.
PARSER_DECLARATIONS = {
    "an enum": ("type c = {red, blue}", ["type c = {red, blue}"]),
    "an individual": ("individual y:t", ["individual y : t"]),
    "a relation": ("relation r(X:t)", ["relation r(X:t)"]),
    "a function": ("function f(X:t) : t", ["function f(X:t) : t"]),
    "an object": (
        "object o = {\n    individual z:t\n}",
        ["individual z : t", "object o"],
    ),
    "a module and an instance": (
        "module m = {\n    individual z:t\n}\ninstance i : m",
        ["individual z : t", "instance i", "module m"],
    ),
    "an isolate": (
        "isolate iso = {\n    individual w:t\n}",
        ["individual w : t", "isolate iso"],
    ),
    "labelled formulas": (
        "individual y:t\naxiom [ax1] y = y\nproperty [p1] y = y",
        ["axiom ax1", "individual y : t", "property p1"],
    ),
    "a parameter": ("parameter p : t", ["parameter p : t"]),
    "an alias": ("alias a = t", ["alias a"]),
    "a trusted isolate": ("trusted isolate iso = this", ["isolate iso"]),
    "one-line actions": (
        "action b(host:t,src:t, dst:t)\naction a(x:t) returns (r:t) = {\n    r := x\n}",
        ["action a(x:t) returns (r:t)", "action b(host:t, src:t, dst:t)"],
    ),
    "an export action": ("export action h(x:t)", ["action h(x:t)", "export h"]),
}

# The regular-expression scan: its pattern's keyword; a function keeps its parameters.
REGULAR_EXPRESSION_SCAN_DECLARATIONS = {
    "an enum": ("type c = {red, blue}", ["type c = {red, blue}"]),
    "an individual": ("individual y:t", ["individual y : t"]),
    "a relation": ("relation r(X:t)", ["relation r(X:t)"]),
    "a function": ("function f(X:t) : t", ["function f(X:t) : t"]),
    "an object": (
        "object o = {\n    individual z:t\n}",
        ["individual z : t", "object o"],
    ),
    "a module": (
        "module m = {\n    individual z:t\n}",
        ["individual z : t", "module m"],
    ),
    "an isolate": (
        "isolate iso = {\n    individual w:t\n}",
        ["individual w : t", "isolate iso"],
    ),
    "a struct": ("type s = struct {\n    f : t\n}", ["type s"]),
    "an export action": ("export action h(x:t)", ["action h(x:t)", "export h"]),
}


def _cases(table):
    return pytest.mark.parametrize("body, want", list(table.values()), ids=list(table))


class TestTheLexerScan:
    """A lexer-scan row reads its source line as its statement, the name once."""

    @_cases(LEXER_SCAN_STATEMENTS)
    def test_a_row_reads_its_statement(self, body, want):
        assert _hovers(_scan_rows(body, LEXER_SCAN)) == want

    @_cases(LEXER_SCAN_UNCHANGED)
    def test_an_action_or_export_row_reads_as_before(self, body, want):
        assert _hovers(_scan_rows(body, LEXER_SCAN)) == want


class TestIvysParser:
    """Ivy's parser's monitor, implement and attribute rows read their statement."""

    @_cases(PARSER_STATEMENTS)
    def test_a_monitor_implement_or_attribute_row_reads_its_statement(self, body, want):
        assert _hovers(_parser_rows(body)) == want

    @_cases(PARSER_DECLARATIONS)
    def test_every_other_row_reads_its_declaration_keyword(self, body, want):
        assert _hovers(_parser_rows(body)) == want


class TestTheRegularExpressionScan:
    """The regular-expression scan's rows state no declaration and read their keyword."""

    @_cases(REGULAR_EXPRESSION_SCAN_DECLARATIONS)
    def test_every_row_reads_its_declaration_keyword(self, body, want):
        assert _hovers(_scan_rows(body, REGULAR_EXPRESSION_SCAN)) == want


@pytest.mark.parametrize(
    "row, want",
    [
        (
            IvySymbol(
                name="t", kind=SymbolKind.Variable, range=(4, 0, 4, 9), detail=": t"
            ),
            "individual t : t",
        ),
        (
            IvySymbol(
                name="red",
                kind=SymbolKind.Class,
                range=(4, 0, 4, 20),
                detail="enum: red, blue",
            ),
            "type red = {red, blue}",
        ),
    ],
    ids=["an individual named like its type", "an enum named like its first value"],
)
def test_a_detail_led_by_punctuation_is_no_statement(row, want):
    """A detail led by punctuation states no declaration, though the name follows."""
    assert format_hover_content(row).split("\n")[1] == want
