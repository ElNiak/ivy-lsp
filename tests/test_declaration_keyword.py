"""Every reading records the keyword a declaration is written with.

A row's ``decl_keyword`` is the keyword its declaration is written with (``relation``,
``var``, ``parameter``, ``instance``, ...), one word of a closed vocabulary. Ivy's
parser reads it on the declaration's own line wherever one parser class covers several
keywords (``relation``, ``function``, ``individual`` and ``var`` are one class; so are
an ``object``, a bodied ``isolate`` and an ``instance``; an ``invariant`` and a
``conjecture``; the two halves of an ``around``), else it takes the class's word; a
member expanded from an instance reads the class's word, never ``instance``. The lexer
scan stores the word it scanned and the regular-expression scan the word of its pattern.
A ``relation`` or ``function`` written with an ``=`` body stores ``derived`` on every
reading; a ``parameter`` with a default stays ``parameter``. The action Ivy's parser
generates for a monitor's body stores its monitor's word, never ``action``. A struct's
field, whose line holds no keyword, stores ``field`` on Ivy's parser's reading, and a
variant's type row ``variant`` (engine-landing 414).

The field travels with the row: ``to_dict`` writes it, ``from_dict`` requires it, and
the worker hand-off and the file cache carry it; a cached row without it is a miss.

Hover writes the field where it wrote the editor kind's word (``relation slept``, not
``individual slept : bool``); a relation drops Ivy's `` : bool``. The outline shows it
as the detail of a row with none. Completion writes it before the detail
(``relation (X:t) : bool``), but shows a detail that already states its declaration as
it is and reads an enum as hover renders it (``type = {red, blue}``). A row with no
recorded keyword reads as before.
"""

import json
import re
import sqlite3

import pytest
from lsprotocol import types as lsp
from lsprotocol.types import SymbolKind

from ivy_lsp.core.indexer.file_cache import PersistentFileCache
from ivy_lsp.core.indexer.parallel_indexer import worker_parse_file
from ivy_lsp.core.parsing.ast_to_symbols import ast_to_symbols
from ivy_lsp.core.parsing.parser_session import IvyParserWrapper
from ivy_lsp.core.parsing.symbols import IvySymbol
from ivy_lsp.core.parsing.tiered_extractor import TieredExtractor
from ivy_lsp.infra.engine_code import running_engine
from ivy_lsp.lsp.completion import get_completions
from ivy_lsp.lsp.document_symbols import ivy_symbol_to_document_symbol
from ivy_lsp.lsp.navigation.hover import format_hover_content

HEAD = "#lang ivy1.7\ntype t\n"
FILENAME = "declaration_keyword.ivy"
PARSER, LEXER_SCAN, REGULAR_EXPRESSION_SCAN = 1, 2, 3

OBJECT_O = "object o = {\n    action c(x:t)\n}\n"

# One body per declaration form, below the header's ``type t`` (line 2).
BODIES = {
    "an enum": "type c = {red, blue}",
    "a struct": "type s = struct {\n    f : t\n}",
    "an individual": "individual y : t",
    "an individual list": "individual a1 : t, a2 : t",
    "a relation": "relation r(X:t)",
    "a 0-ary relation": "relation s",
    "a relation list": "relation r1(X:t), r2(X:t)",
    "a function": "function f(X:t) : t",
    "a boolean function": "function g(X:t) : bool",
    "a function with a body": "function h(X:t) : t = X",
    "a relation with a body": "relation d(X:t) = X = X",
    "a derived": "individual y : t\nderived e(X:t) = X = y",
    "a var": "var w : t",
    "a parameter": "parameter p : t",
    "a parameter with a default": "parameter q : bool = true",
    "an alias": "alias a = t",
    "a definition": "individual zero : t\ndefinition zero = zero",
    "an object": "object o = {\n    individual oi : t\n}",
    "a module and an instance": (
        "module m(u) = {\n    individual mi : u\n}\ninstance i : m(t)"
    ),
    "an isolate": "isolate iso = {\n    individual w : t\n}",
    "a trusted isolate": "trusted isolate tiso = this",
    "labelled formulas": (
        "individual y : t\naxiom [ax1] y = y\nproperty [p1] y = y\n"
        "invariant [inv1] y = y\nconjecture [cj1] y = y"
    ),
    "actions": ("action a1(x:t) = {\n}\nexport action ea(x:t)\nimport action ia(x:t)"),
    "monitors": OBJECT_O + "after o.c {\n}\nbefore o.c {\n}\nimplement o.c {\n}",
    "an around": (
        "individual z : t\n"
        + OBJECT_O
        + "around o.c {\n    z := x;\n    ...\n    z := x\n}"
    ),
    "an interpretation": "type b\ninterpret b -> bv[8]",
    "an attribute": "attribute radix=16",
    "a dotted relation": "object a = {}\nrelation a.r(X:t)",
    "an instance's definition": (
        "module m = {\n    individual x : t\n    definition x = x\n}\ninstance i : m"
    ),
    "an object's interpretation": (
        "object o = {\n    type u\n    interpret u -> bv[8]\n}"
    ),
}

# (line, name, keyword) of every row below the header, by reading. Ivy's
# process-wide counters are read as N (``def4`` is ``defN``, ``o_c[after5]`` is
# ``o_c[afterN]``).
PARSER_KEYWORDS = {
    "an enum": [(3, "c", "type")],
    "a struct": [(3, "s", "type"), (4, "f", "field")],
    "an individual": [(3, "y", "individual")],
    "an individual list": [(3, "a1", "individual"), (3, "a2", "individual")],
    "a relation": [(3, "r", "relation")],
    "a 0-ary relation": [(3, "s", "relation")],
    "a relation list": [(3, "r1", "relation"), (3, "r2", "relation")],
    "a function": [(3, "f", "function")],
    "a boolean function": [(3, "g", "function")],
    "a function with a body": [(3, "h", "derived")],
    "a relation with a body": [(3, "d", "derived")],
    "a derived": [(3, "y", "individual"), (4, "e", "derived")],
    "a var": [(3, "w", "var")],
    "a parameter": [(3, "p", "parameter")],
    "a parameter with a default": [(3, "q", "parameter")],
    "an alias": [(3, "a", "alias")],
    "a definition": [(3, "zero", "individual"), (4, "defN", "definition")],
    "an object": [(3, "o", "object"), (4, "oi", "individual")],
    "a module and an instance": [
        (3, "m", "module"),
        (6, "i", "instance"),
        (6, "mi", "individual"),
    ],
    "an isolate": [(3, "iso", "isolate"), (4, "w", "individual")],
    "a trusted isolate": [(3, "tiso", "isolate")],
    "labelled formulas": [
        (3, "y", "individual"),
        (4, "ax1", "axiom"),
        (5, "p1", "property"),
        (6, "inv1", "invariant"),
        (7, "cj1", "conjecture"),
    ],
    "actions": [
        (3, "a1", "action"),
        (5, "ea", "export"),
        (5, "ea", "export action"),
        (6, "ia", "import"),
        (6, "ia", "import action"),
    ],
    "monitors": [
        (3, "o", "object"),
        (4, "c", "action"),
        (6, "c", "after"),
        (6, "o_c[afterN]", "after"),
        (8, "c", "before"),
        (8, "o_c[beforeN]", "before"),
        (10, "c", "implement"),
        (10, "o_c[implementN]", "implement"),
    ],
    "an around": [
        (3, "z", "individual"),
        (4, "o", "object"),
        (5, "c", "action"),
        (7, "c", "around"),
        (7, "c", "around"),
        (7, "o_c[afterN]", "around"),
        (7, "o_c[beforeN]", "around"),
    ],
    "an interpretation": [(3, "b", "type"), (4, "interpN", "interpret")],
    "an attribute": [(3, "radix", "attribute")],
    "a dotted relation": [(3, "a", "object"), (4, "r", "relation")],
    "an instance's definition": [
        (3, "m", "module"),
        (7, "defN", "definition"),
        (7, "i", "instance"),
        (7, "x", "individual"),
    ],
    "an object's interpretation": [
        (3, "o", "object"),
        (4, "u", "type"),
        (5, "interpN", "interpret"),
    ],
}

LEXER_SCAN_KEYWORDS = {
    "an enum": [(3, "c", "type")],
    "a struct": [(3, "s", "type")],
    "an individual": [(3, "y", "individual")],
    "an individual list": [(3, "a1", "individual"), (3, "a2", "individual")],
    "a relation": [(3, "r", "relation")],
    "a 0-ary relation": [(3, "s", "relation")],
    "a relation list": [(3, "r1", "relation"), (3, "r2", "relation")],
    "a function": [(3, "f", "function")],
    "a boolean function": [(3, "g", "function")],
    "a function with a body": [(3, "h", "derived")],
    "a relation with a body": [(3, "d", "derived")],
    "a derived": [(3, "y", "individual"), (4, "e", "derived")],
    "a var": [(3, "w", "var")],
    "a parameter": [(3, "p", "parameter")],
    "a parameter with a default": [(3, "q", "parameter")],
    "an alias": [(3, "a", "alias")],
    "a definition": [(3, "zero", "individual"), (4, "zero", "definition")],
    "an object": [(3, "o", "object"), (4, "oi", "individual")],
    "a module and an instance": [
        (3, "m", "module"),
        (4, "mi", "individual"),
        (6, "i", "instance"),
    ],
    "an isolate": [(3, "iso", "isolate"), (4, "w", "individual")],
    "a trusted isolate": [(3, "tiso", "isolate")],
    "labelled formulas": [
        (3, "y", "individual"),
        (4, "ax1", "axiom"),
        (5, "p1", "property"),
        (6, "inv1", "invariant"),
        (7, "cj1", "conjecture"),
    ],
    "actions": [
        (3, "a1", "action"),
        (5, "ea", "export"),
        (5, "ea", "export action"),
        (6, "ia", "import"),
        (6, "ia", "import action"),
    ],
    "monitors": [
        (3, "o", "object"),
        (4, "c", "action"),
        (6, "o.c", "after"),
        (8, "o.c", "before"),
        (10, "o.c", "implement"),
    ],
    "an around": [
        (3, "z", "individual"),
        (4, "o", "object"),
        (5, "c", "action"),
        (7, "o.c", "around"),
    ],
    "an interpretation": [(3, "b", "type"), (4, "b", "interpret")],
    "an attribute": [(3, "radix", "attribute")],
    "a dotted relation": [(3, "a", "object"), (4, "r", "relation")],
    "an instance's definition": [
        (3, "m", "module"),
        (4, "x", "individual"),
        (5, "x", "definition"),
        (7, "i", "instance"),
    ],
    "an object's interpretation": [
        (3, "o", "object"),
        (4, "u", "type"),
        (5, "u", "interpret"),
    ],
}

REGULAR_EXPRESSION_SCAN_KEYWORDS = {
    "an enum": [(3, "c", "type")],
    "a struct": [(3, "s", "type")],
    "an individual": [(3, "y", "individual")],
    "an individual list": [(3, "a1", "individual"), (3, "a2", "individual")],
    "a relation": [(3, "r", "relation")],
    "a 0-ary relation": [(3, "s", "relation")],
    "a relation list": [(3, "r1", "relation"), (3, "r2", "relation")],
    "a function": [(3, "f", "function")],
    "a boolean function": [(3, "g", "function")],
    "a function with a body": [(3, "h", "derived")],
    "a relation with a body": [(3, "d", "derived")],
    "a derived": [(3, "y", "individual")],
    "a definition": [(3, "zero", "individual")],
    "an object": [(3, "o", "object"), (4, "oi", "individual")],
    "a module and an instance": [(3, "m", "module"), (4, "mi", "individual")],
    "an isolate": [(3, "iso", "isolate"), (4, "w", "individual")],
    "labelled formulas": [(3, "y", "individual")],
    "actions": [
        (3, "a1", "action"),
        (5, "ea", "export"),
        (5, "ea", "export action"),
        (6, "ia", "import"),
        (6, "ia", "import action"),
    ],
    "monitors": [(3, "o", "object"), (4, "c", "action")],
    "an around": [(3, "z", "individual"), (4, "o", "object"), (5, "c", "action")],
    "an interpretation": [(3, "b", "type")],
    "a dotted relation": [(3, "a", "object"), (4, "a.r", "relation")],
}

# Slice 2a's closed vocabulary (66 R4, 103 reading 4), and engine-landing 414's
# ``field`` (a struct field's row) and ``variant`` (a variant's type row).
VOCABULARY = frozenset(
    {
        "relation",
        "function",
        "individual",
        "var",
        "parameter",
        "action",
        "import action",
        "export action",
        "local var",
        "derived",
        "definition",
        "export",
        "import",
        "include",
        "type",
        "object",
        "module",
        "isolate",
        "instance",
        "alias",
        "before",
        "after",
        "around",
        "implement",
        "property",
        "axiom",
        "conjecture",
        "invariant",
        "theorem",
        "schema",
        "interpret",
        "attribute",
        "destructor",
        "constructor",
        "native",
        "field",
        "variant",
    }
)

_COUNTED = re.compile(r"(def|interp)\d+$")
_COUNTED_MIXER = re.compile(r"\[(before|after|around|implement)\d+\]$")


def _parse(body):
    source = HEAD + body + "\n"
    result = IvyParserWrapper().parse(source, FILENAME)
    assert result.success, f"Parse failed: {result.errors}"
    return result


def _parser_rows(body):
    source = HEAD + body + "\n"
    return ast_to_symbols(_parse(body).ast, FILENAME, source)


def _scan_rows(body, tier):
    result = TieredExtractor().extract(HEAD + body + "\n", FILENAME, force_tier=tier)
    assert result.tier_used == tier
    return result.symbols


def _rows(body, tier):
    return _parser_rows(body) if tier == PARSER else _scan_rows(body, tier)


def _walk(rows):
    for row in rows:
        yield row
        yield from _walk(row.children)


def _counted(name):
    return _COUNTED_MIXER.sub(r"[\1N]", _COUNTED.sub(r"\1N", name))


def _keywords(rows):
    return sorted(
        (row.range[0] + 1, _counted(row.name), row.decl_keyword)
        for row in _walk(rows)
        if row.range[0] > 1
    )


def _row(rows, name):
    (found,) = [row for row in _walk(rows) if _counted(row.name) == name]
    return found


def _cases(table):
    return pytest.mark.parametrize(
        "body, want", [(BODIES[k], v) for k, v in table.items()], ids=list(table)
    )


class TestTheControls:
    """The helpers read the tier they name, or fail."""

    def test_the_parser_helper_refuses_a_source_ivy_rejects(self):
        with pytest.raises(AssertionError, match="Parse failed"):
            _parser_rows("relation r(X:t")


class TestTheVocabulary:
    def test_the_vocabulary_is_the_expected_one(self):
        from ivy_lsp.core.parsing.symbols import DECL_KEYWORDS

        assert DECL_KEYWORDS == VOCABULARY

    @pytest.mark.parametrize("tier", [PARSER, LEXER_SCAN, REGULAR_EXPRESSION_SCAN])
    def test_every_row_of_every_reading_records_a_word_of_the_vocabulary(self, tier):
        for name, body in BODIES.items():
            for row in _walk(_rows(body, tier)):
                assert row.decl_keyword in VOCABULARY, (tier, name, row)


class TestIvysParser:
    """Ivy's parser reads the keyword as written, else its class's word."""

    @_cases(PARSER_KEYWORDS)
    def test_every_row_records_its_keyword(self, body, want):
        assert _keywords(_parser_rows(body)) == want

    def test_an_unlabelled_formula_records_the_keyword_its_line_starts_with(self):
        # Ivy names an unlabelled formula by its counter (``invar1``), which is
        # not written: the keyword starting the statement is read instead.
        rows = _parser_rows(
            "individual y : t\ninvariant y = y\nexplicit invariant y = y\n"
            "conjecture y = y"
        )
        assert [r.decl_keyword for r in _walk(rows) if r.range[0] > 2] == [
            "invariant",
            "invariant",
            "conjecture",
        ]

    def test_a_labelled_invariant_in_an_object_records_invariant(self):
        rows = _parser_rows(
            "individual y : t\nobject o = {\n    invariant [inv2] y = y\n}"
        )
        assert _row(rows, "inv2").decl_keyword == "invariant"

    @pytest.mark.parametrize(
        "body, name, want",
        [
            (
                "module m(u,v) = {\n    individual mi : u\n}\n"
                "instance i : m(t,\n    t)",
                "i",
                "instance",
            ),
            ("individual f(X:t,\n    Y:t) : t", "f", "individual"),
            ("var v(X:t,\n    Y:t) : bool", "v", "var"),
        ],
        ids=["an instance", "an individual", "a var"],
    )
    def test_a_declaration_continued_on_the_next_line_is_read(self, body, name, want):
        # The declaration's line leaves a parenthesis open.
        assert _row(_parser_rows(body), name).decl_keyword == want

    def test_a_label_after_other_code_on_its_line_is_read(self):
        # The line starts ``object``, so only the ``[label]`` tells the keyword.
        rows = _parser_rows("individual y : t\nobject o = { invariant [inv3] y = y }")
        assert _row(rows, "inv3").decl_keyword == "invariant"


class TestTheLexerScan:
    """The lexer scan stores the word it scanned; an ``=`` body stores ``derived``."""

    @_cases(LEXER_SCAN_KEYWORDS)
    def test_every_row_records_its_keyword(self, body, want):
        assert _keywords(_scan_rows(body, LEXER_SCAN)) == want


class TestTheRegularExpressionScan:
    """The regular-expression scan stores its pattern's word."""

    @_cases(REGULAR_EXPRESSION_SCAN_KEYWORDS)
    def test_every_row_records_its_keyword(self, body, want):
        assert _keywords(_scan_rows(body, REGULAR_EXPRESSION_SCAN)) == want


class TestSyntheticNames:
    """A generated name is synthetic, nested or not."""

    def test_an_action_generated_for_a_monitor_is_synthetic(self):
        rows = _parser_rows(BODIES["monitors"])
        generated = [row for row in _walk(rows) if "[" in row.name]
        assert len(generated) == 3
        assert all(row.synthetic for row in generated)

    def test_a_written_action_is_not_synthetic(self):
        rows = _parser_rows(BODIES["monitors"])
        written = [row for row in _walk(rows) if row.name == "c"]
        assert written and not any(row.synthetic for row in written)

    def test_a_definition_nested_in_an_instance_stays_synthetic(self):
        assert _row(_parser_rows(BODIES["an instance's definition"]), "defN").synthetic

    def test_an_interpretation_nested_in_an_object_stays_synthetic(self):
        rows = _parser_rows(BODIES["an object's interpretation"])
        assert _row(rows, "interpN").synthetic


class TestDetails:
    """A parameter with a default reads like an individual.

    The regular-expression scan's function keeps its parameters, and a dotted sort
    is read whole.
    """

    def test_a_parameter_with_a_default_gets_an_individuals_detail(self):
        rows = _parser_rows(BODIES["a parameter with a default"])
        assert _row(rows, "q").detail == ": bool"

    def test_a_parameter_without_a_default_keeps_its_detail(self):
        assert _row(_parser_rows(BODIES["a parameter"]), "p").detail == ": t"

    @pytest.mark.parametrize(
        "body, name, want",
        [
            ("function f(X:t) : t", "f", "(X:t) : t"),
            ("function g(X:t, Y:t) : bool", "g", "(X:t, Y:t) : bool"),
            ("function k : t", "k", ": t"),
            (
                "object ip = {\n    type addr\n}\nfunction df(X:t) : ip.addr",
                "df",
                "(X:t) : ip.addr",
            ),
            (
                "object ip = {\n    type addr\n}\nindividual da : ip.addr",
                "da",
                ": ip.addr",
            ),
        ],
        ids=[
            "parameters",
            "two parameters",
            "no parameters",
            "a dotted sort",
            "an individual's dotted sort",
        ],
    )
    def test_the_regular_expression_scans_details(self, body, name, want):
        assert _row(_scan_rows(body, REGULAR_EXPRESSION_SCAN), name).detail == want


def _hover(row):
    return format_hover_content(row).split("\n")[1]


class TestHover:
    """Hover writes the recorded keyword where it wrote the editor kind's word."""

    @pytest.mark.parametrize(
        "body, name, want",
        [
            ("relation r(X:t)", "r", "relation r(X:t)"),
            ("relation s", "s", "relation s"),
            ("function g(X:t) : bool", "g", "function g(X:t) : bool"),
            ("function f(X:t) : t", "f", "function f(X:t) : t"),
            ("var w : t", "w", "var w : t"),
            ("parameter q : bool = true", "q", "parameter q : bool"),
            ("function h(X:t) : t = X", "h", "derived h"),
            ("relation d(X:t) = X = X", "d", "derived d"),
            (BODIES["a definition"], "defN", None),
            (BODIES["a module and an instance"], "i", "instance i"),
            (BODIES["a module and an instance"], "m", "module m"),
            (BODIES["a module and an instance"], "mi", "individual mi : t"),
            (BODIES["an isolate"], "iso", "isolate iso"),
            (BODIES["labelled formulas"], "inv1", "invariant inv1"),
            (BODIES["labelled formulas"], "cj1", "conjecture cj1"),
            (BODIES["labelled formulas"], "ax1", "axiom ax1"),
            (BODIES["an interpretation"], "interpN", None),
        ],
        ids=[
            "a relation drops bool",
            "a 0-ary relation",
            "a boolean function keeps bool",
            "a function",
            "a var",
            "a parameter with a default",
            "a function with a body",
            "a relation with a body",
            "a definition",
            "an instance",
            "a module",
            "an instance's member",
            "an isolate",
            "an invariant",
            "a conjecture",
            "an axiom",
            "an interpretation",
        ],
    )
    def test_ivys_parsers_rows(self, body, name, want):
        row = _row(_parser_rows(body), name)
        got = _hover(row)
        if want is None:
            # A generated name keeps Ivy's spelling: the keyword, then the name.
            assert got == f"{row.decl_keyword} {row.name}"
        else:
            assert got == want

    def test_an_actions_row_reads_as_before(self):
        rows = _parser_rows(BODIES["actions"])
        methods = [r for r in _walk(rows) if r.kind == SymbolKind.Method]
        assert sorted(_hover(r) for r in methods) == [
            "action a1(x:t)",
            "action ea(x:t)",
            "action ia(x:t)",
        ]

    def test_an_arounds_halves_read_their_statements(self):
        rows = _parser_rows(BODIES["an around"])
        halves = [
            r for r in _walk(rows) if r.name == "c" and r.decl_keyword == "around"
        ]
        assert sorted(_hover(r) for r in halves) == ["after o.c", "before o.c"]

    def test_a_detail_led_by_a_keyword_does_not_override_the_recorded_one(self):
        # The regular-expression scan writes ``relation`` as a 0-ary relation's
        # whole detail; written with a body, the row records ``derived``.
        row = _row(_scan_rows("relation s = true", REGULAR_EXPRESSION_SCAN), "s")
        assert _hover(row) == "derived s"

    def test_a_row_with_no_keyword_reads_the_kinds_word(self):
        row = IvySymbol(
            name="slept", kind=SymbolKind.Variable, range=(4, 0, 4, 9), detail=": bool"
        )
        assert _hover(row) == "individual slept : bool"

    def test_a_relation_built_in_memory_drops_bool(self):
        row = IvySymbol(
            name="slept",
            kind=SymbolKind.Variable,
            range=(4, 0, 4, 9),
            detail=": bool",
            decl_keyword="relation",
        )
        assert _hover(row) == "relation slept"

    def test_a_relation_keeps_a_bool_parameter(self):
        row = IvySymbol(
            name="r",
            kind=SymbolKind.Function,
            range=(4, 0, 4, 9),
            detail="(X:bool) : bool",
            decl_keyword="relation",
        )
        assert _hover(row) == "relation r(X:bool)"


class TestTheOutline:
    """A row with no detail shows its keyword as its detail; the row is not written."""

    @pytest.mark.parametrize(
        "body, name, want",
        [
            (BODIES["an object"], "o", "object"),
            (BODIES["a module and an instance"], "m", "module"),
            (BODIES["a module and an instance"], "i", "instance"),
            (BODIES["an isolate"], "iso", "isolate"),
            (BODIES["an alias"], "a", "alias"),
            (BODIES["labelled formulas"], "ax1", "axiom"),
            (BODIES["labelled formulas"], "inv1", "invariant"),
            (BODIES["an individual"], "y", ": t"),
            (BODIES["an enum"], "c", "enum: red, blue"),
        ],
        ids=[
            "an object",
            "a module",
            "an instance",
            "an isolate",
            "an alias",
            "an axiom",
            "an invariant",
            "a detail kept",
            "an enum kept",
        ],
    )
    def test_ivys_parsers_rows(self, body, name, want):
        row = _row(_parser_rows(body), name)
        before = row.detail
        assert ivy_symbol_to_document_symbol(row).detail == want
        assert row.detail == before

    def test_a_lexer_scan_row_keeps_its_source_line(self):
        row = _row(_scan_rows(BODIES["an object"], LEXER_SCAN), "o")
        assert ivy_symbol_to_document_symbol(row).detail == "object o = {"

    def test_a_row_with_no_keyword_and_no_detail_has_none(self):
        row = IvySymbol(name="o", kind=SymbolKind.Module, range=(4, 0, 4, 9))
        assert ivy_symbol_to_document_symbol(row).detail is None

    def test_a_nested_row_shows_its_keyword(self):
        rows = _parser_rows(BODIES["an instance's definition"])
        outline = ivy_symbol_to_document_symbol(_row(rows, "i"))
        assert outline.detail == "instance"
        assert {c.name: c.detail for c in outline.children}["x"] == ": t"


class _Indexer:
    """The two lookups completion asks of an indexer, over fixed rows."""

    def __init__(self, rows):
        self._rows = rows

    def get_symbols_in_scope(self, filepath):
        return self._rows

    def lookup_qualified_symbols(self, name):
        return [row for row in _walk(self._rows) if row.name == name]


def _completion_details(rows, line=""):
    """Each symbol item's detail, completing at the end of *line*."""
    position = lsp.Position(line=0, character=len(line))
    items = get_completions(_Indexer(rows), FILENAME, position, [line]).items
    return {
        item.label: item.detail
        for item in items
        if item.kind != lsp.CompletionItemKind.Keyword
    }


class TestCompletion:
    """Completion writes the keyword before the detail, without doubling it."""

    def test_ivys_parsers_rows(self):
        body = "\n".join(
            [
                "type c = {red, blue}",
                "relation r(X:t)",
                "relation s",
                "function f(X:t) : t",
                "individual y : t",
                "object o = {\n    relation inner(X:t)\n}",
                "alias a = t",
            ]
        )
        got = _completion_details(_parser_rows(body))
        assert got["c"] == "type = {red, blue}"
        assert got["r"] == "relation (X:t) : bool"
        assert got["s"] == "relation : bool"
        assert got["f"] == "function (X:t) : t"
        assert got["y"] == "individual : t"
        assert got["o"] == "object"
        assert got["inner"] == "relation (X:t) : bool"
        assert got["a"] == "alias"

    def test_a_dot_access_item(self):
        rows = _parser_rows("object o = {\n    relation inner(X:t)\n}")
        got = _completion_details(rows, line="o.")
        assert got == {"inner": "relation (X:t) : bool"}

    def test_a_detail_that_states_its_declaration_is_shown_as_it_is(self):
        rows = _scan_rows(
            "relation r(X:t)\ntype c = {red, blue}\nobject o = {\n}", LEXER_SCAN
        )
        got = _completion_details(rows)
        assert got["r"] == "relation r(X:t)"
        assert got["c"] == "type c = {red, blue}"
        assert got["o"] == "object o = {"

    def test_a_monitor_row_is_shown_as_it_is(self):
        monitors = [
            row
            for row in _walk(_parser_rows(BODIES["monitors"]))
            if row.name == "c" and row.decl_keyword in {"after", "before", "implement"}
        ]
        got = sorted(_completion_details([row])["c"] for row in monitors)
        assert got == ["after o.c", "before o.c", "implement o.c"]

    def test_a_keyword_detail_is_not_doubled(self):
        row = IvySymbol(
            name="m",
            kind=SymbolKind.Module,
            range=(3, 0, 3, 9),
            detail="module",
            decl_keyword="module",
        )
        assert _completion_details([row]) == {"m": "module"}

    def test_a_row_with_no_keyword_keeps_its_detail(self):
        row = IvySymbol(
            name="y", kind=SymbolKind.Variable, range=(3, 0, 3, 9), detail=": t"
        )
        assert _completion_details([row]) == {"y": ": t"}

    def test_the_row_is_not_written(self):
        rows = _parser_rows("relation r(X:t)")
        _completion_details(rows)
        assert _row(rows, "r").detail == "(X:t) : bool"


class TestTheRoutes:
    """The field travels with the row, and a row without it is refused."""

    def test_to_dict_writes_it_at_every_depth(self):
        rows = _parser_rows(BODIES["an instance's definition"])
        stored = _row(rows, "i").to_dict()
        assert stored["decl_keyword"] == "instance"
        assert {c["name"]: c["decl_keyword"] for c in stored["children"]}[
            "x"
        ] == "individual"

    def test_from_dict_reads_it_back(self):
        row = _row(_parser_rows(BODIES["labelled formulas"]), "inv1")
        assert IvySymbol.from_dict(row.to_dict()).decl_keyword == "invariant"

    def test_from_dict_refuses_a_row_without_it(self):
        stored = _row(_parser_rows("relation r(X:t)"), "r").to_dict()
        del stored["decl_keyword"]
        with pytest.raises(KeyError):
            IvySymbol.from_dict(stored)

    def test_from_dict_refuses_a_child_without_it(self):
        stored = _row(_parser_rows(BODIES["an object"]), "o").to_dict()
        del stored["children"][0]["decl_keyword"]
        with pytest.raises(KeyError):
            IvySymbol.from_dict(stored)

    def test_the_worker_hand_off_carries_it(self, tmp_path):
        path = tmp_path / "w.ivy"
        path.write_text(HEAD + BODIES["labelled formulas"] + "\n")
        result = worker_parse_file(str(path))
        assert result.success
        got = {d["name"]: d["decl_keyword"] for d in result.symbols}
        assert got["inv1"] == "invariant"
        assert got["ax1"] == "axiom"

    @pytest.fixture
    def told_engine(self, monkeypatch):
        """Tell this process its engine commit: only then is a row stored."""
        monkeypatch.setenv("IVY_ENGINE_MODE", "pinned")
        monkeypatch.setenv("IVY_ENGINE_COMMIT", "a" * 40)
        running_engine.cache_clear()
        yield
        running_engine.cache_clear()

    @pytest.mark.usefixtures("told_engine")
    def test_the_file_cache_carries_it(self, tmp_path):
        path = tmp_path / "c.ivy"
        path.write_text(HEAD + "relation r(X:t)\n")
        rows = _parser_rows("relation r(X:t)")
        cache = PersistentFileCache(str(tmp_path), cache_dir=str(tmp_path / "cache"))
        cache.put(str(path), None, rows, includes=[], requirements=[])
        cache.close()
        again = PersistentFileCache(str(tmp_path), cache_dir=str(tmp_path / "cache"))
        try:
            entry = again.get(str(path))
            assert entry is not None
            assert _row(entry.symbols, "r").decl_keyword == "relation"
        finally:
            again.close()

    @pytest.mark.usefixtures("told_engine")
    def test_a_cached_row_without_it_is_a_miss(self, tmp_path):
        path = tmp_path / "c.ivy"
        path.write_text(HEAD + "relation r(X:t)\n")
        cache = PersistentFileCache(str(tmp_path), cache_dir=str(tmp_path / "cache"))
        rows = _parser_rows("relation r(X:t)")
        cache.put(str(path), None, rows, includes=[], requirements=[])
        cache.close()
        (db_path,) = (tmp_path / "cache").glob("*/index.db")
        db = sqlite3.connect(str(db_path))
        (stored,) = db.execute("SELECT symbols_json FROM file_cache").fetchone()
        rows = json.loads(stored)
        for row in rows:
            del row["decl_keyword"]
        db.execute("UPDATE file_cache SET symbols_json=?", (json.dumps(rows),))
        db.commit()
        db.close()
        again = PersistentFileCache(str(tmp_path), cache_dir=str(tmp_path / "cache"))
        try:
            assert again.get(str(path)) is None
        finally:
            again.close()
