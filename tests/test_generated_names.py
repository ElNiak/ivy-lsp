"""A row is synthetic exactly when Ivy's parser invented its name.

Ivy's parser makes up a name for a declaration its source leaves unnamed: a
monitor's or an ``implement``'s body (``append[after12]``) and an unlabelled
formula, definition, interpretation or native block (``prop27``, ``def12``). The
number comes from a counter over the whole parse. One test reads a name as
invented: its last dot-separated part is wholly one of Ivy's counter prefixes
(``axiom conj def interp invar native prop sch thm``) followed by digits, or the
name ends with a bracketed ``[<kind><digits>]`` (``before after around implement
asrt``). Every converter of Ivy's parser's rows uses that test, so:

- a monitor's or an ``implement``'s own row is marked only when its target's name
  is invented, and a library module's expansion (``vector[t].get``) is a written
  name, brackets and all;
- an unlabelled formula's counter name is marked, a ``[label]``ed one is not;
- ``defN``, ``interpN`` and ``nativeN`` stay marked;
- the lexer scan reads names from the source and marks none.

An unlabelled formula whose line cannot say its keyword (one expanded at an
``instance`` line) takes it from its counter prefix: ``invar`` gives
``invariant``. ``without_ivy_numbers`` drops the number of every prefix the test
knows. Workspace symbols' empty query lists invented rows after written ones and
cuts at its cap, so an invented row is left out while the cap's worth of written
rows exists.
"""

import re

import pytest

from ivy_lsp.core.parsing.ast_to_symbols import ast_to_symbols
from ivy_lsp.core.parsing.parser_session import IvyParserWrapper
from ivy_lsp.core.parsing.tiered_extractor import TieredExtractor
from ivy_lsp.lsp.library_index import without_ivy_numbers
from ivy_lsp.lsp.workspace_symbols import MAX_RESULTS, flatten_symbols, search_symbols

# Ivy's own parse makes the generated names; without Ivy there are none.
pytest.importorskip("ivy")

HEAD = "#lang ivy1.7\ntype t\n"
FILENAME = "generated_names.ivy"
LEXER_SCAN = 2

# Counters differ between parses: compare names with the number replaced by N.
_COUNTER = re.compile(r"\b(axiom|conj|def|interp|invar|native|prop|sch|thm)\d+$")
_BRACKETED = re.compile(r"\[(before|after|around|implement|asrt)\d+\]$")

VECTOR = "include collections\nindividual v : vector[t]"
FORMULAS = (
    "individual y : t\n"
    "property y = y\n"
    "axiom y = y\n"
    "conjecture y = y\n"
    "invariant y = y\n"
    "property [p1] y = y\n"
    "axiom [a1] y = y\n"
    "conjecture [c1] y = y\n"
    "invariant [i1] y = y"
)
INSTANCE_FORMULAS = (
    "module m = {\n"
    "    individual x : t\n"
    "    invariant x = x\n"
    "    conjecture x = x\n"
    "    property x = x\n"
    "}\n"
    "instance i : m"
)
NUMBERED_BLOCKS = (
    "module m = {\n    individual x : t\n    definition x = x\n}\ninstance i : m\n"
    "type b\ninterpret b -> bv[8]\n"
    "<<< header\n#include <stdio.h>\n>>>"
)
# A written object whose name happens to look like a counter name: the names
# under it are written, and so is a monitor's target there.
COUNTER_SHAPED_PARENT = (
    "individual x : t\n"
    "object prop9 = {\n"
    "    action c(y:t)\n"
    "    property [p2] x = x\n"
    "}\n"
    "after prop9.c {\n"
    "}"
)


def _parser_rows(body):
    source = HEAD + body + "\n"
    result = IvyParserWrapper().parse(source, FILENAME)
    assert result.success, f"Parse failed: {result.errors}"
    return ast_to_symbols(result.ast, FILENAME, source)


def _walk(rows):
    for row in rows:
        yield row
        yield from _walk(row.children)


def _counted(name):
    return _BRACKETED.sub(
        lambda m: f"[{m.group(1)}N]", _COUNTER.sub(lambda m: f"{m.group(1)}N", name)
    )


def _named(rows, name):
    return [row for row in _walk(rows) if _counted(row.name) == name]


def _row(rows, name):
    (found,) = _named(rows, name)
    return found


class TestMonitorsOfALibraryExpansion:
    """A written target keeps its monitor's row unmarked, brackets and all."""

    def test_a_monitor_of_an_expansions_action_is_not_synthetic(self):
        rows = _parser_rows(VECTOR)
        own = [
            row
            for row in _walk(rows)
            if (row.detail or "").startswith(
                ("before vector[t].", "after vector[t].", "implement vector[t].")
            )
        ]
        assert len(own) > 10
        assert not any(row.synthetic for row in own), [
            (row.name, row.detail) for row in own if row.synthetic
        ]

    def test_the_generated_bodies_of_an_expansions_monitors_are_synthetic(self):
        rows = _parser_rows(VECTOR)
        bodies = [row for row in _walk(rows) if _BRACKETED.search(row.name)]
        assert {_counted(row.name) for row in bodies} >= {
            "append[afterN]",
            "get[implementN]",
        }
        assert all(row.synthetic for row in bodies)

    def test_the_expansions_native_blocks_are_synthetic(self):
        native = _named(_parser_rows(VECTOR), "vector[t].impl.nativeN")
        assert native and all(row.synthetic for row in native)


class TestUnlabelledFormulas:
    """An unlabelled formula's counter name is invented; a label is written."""

    @pytest.mark.parametrize("name", ["propN", "axiomN", "conjN", "invarN"])
    def test_an_unlabelled_formula_is_synthetic(self, name):
        assert _row(_parser_rows(FORMULAS), name).synthetic

    @pytest.mark.parametrize("name", ["p1", "a1", "c1", "i1"])
    def test_a_labelled_formula_is_not_synthetic(self, name):
        assert not _row(_parser_rows(FORMULAS), name).synthetic

    def test_a_label_under_a_counter_shaped_parent_is_not_synthetic(self):
        assert not _row(_parser_rows(COUNTER_SHAPED_PARENT), "p2").synthetic

    def test_a_monitor_of_a_counter_shaped_parents_action_is_not_synthetic(self):
        rows = _parser_rows(COUNTER_SHAPED_PARENT)
        (own,) = [row for row in _walk(rows) if row.detail == "after prop9.c"]
        assert not own.synthetic

    def test_that_monitors_body_is_synthetic(self):
        rows = _parser_rows(COUNTER_SHAPED_PARENT)
        bodies = [row for row in _walk(rows) if _BRACKETED.search(row.name)]
        assert len(bodies) == 1 and bodies[0].synthetic


class TestNumberedBlocks:
    """A definition's, an interpretation's and a native block's names stay marked."""

    @pytest.mark.parametrize("name", ["defN", "interpN", "nativeN"])
    def test_a_numbered_block_is_synthetic(self, name):
        assert _row(_parser_rows(NUMBERED_BLOCKS), name).synthetic

    def test_a_written_declaration_beside_them_is_not_synthetic(self):
        rows = _parser_rows(NUMBERED_BLOCKS)
        assert not _row(rows, "b").synthetic
        assert not _row(rows, "m").synthetic


class TestAFormulasKeywordAtAnInstanceLine:
    """A formula expanded at an ``instance`` line takes its keyword from its prefix."""

    def test_an_unlabelled_invariant_stores_invariant(self):
        assert _row(_parser_rows(INSTANCE_FORMULAS), "invarN").decl_keyword == (
            "invariant"
        )

    def test_an_unlabelled_conjecture_stores_conjecture(self):
        assert _row(_parser_rows(INSTANCE_FORMULAS), "conjN").decl_keyword == (
            "conjecture"
        )

    def test_an_unlabelled_property_stores_property(self):
        assert _row(_parser_rows(INSTANCE_FORMULAS), "propN").decl_keyword == (
            "property"
        )

    def test_each_is_synthetic(self):
        rows = _parser_rows(INSTANCE_FORMULAS)
        assert all(_row(rows, n).synthetic for n in ("invarN", "conjN", "propN"))


class TestTheLexerScan:
    """A lexer-scan row's name is read from the source, so it is never invented."""

    def test_no_lexer_scan_row_is_synthetic(self):
        source = HEAD + FORMULAS + "\n" + NUMBERED_BLOCKS + "\n"
        result = TieredExtractor().extract(source, FILENAME, force_tier=LEXER_SCAN)
        assert result.tier_used == LEXER_SCAN
        rows = list(_walk(result.symbols))
        assert rows and not any(row.synthetic for row in rows)


class TestWithoutIvyNumbers:
    """Every prefix the test knows loses its number when library rows are keyed."""

    @pytest.mark.parametrize(
        "name, want",
        [
            ("o.conj12", "o.conj"),
            ("axiom3", "axiom"),
            ("thm4", "thm"),
            ("o.sch5", "o.sch"),
            ("def107", "def"),
            ("prop27", "prop"),
            ("vector[t].spec.append[after133]", "vector[t].spec.append[after]"),
            ("vector[t].get", "vector[t].get"),
        ],
    )
    def test_the_number_is_dropped(self, name, want):
        assert without_ivy_numbers(name) == want


class TestTheEmptyQuerysCut:
    """An invented row is left out while the cap's worth of written rows exists."""

    def test_an_unlabelled_property_misses_the_cut(self):
        written = [f"z{i:03d}" for i in range(MAX_RESULTS)]
        body = "\n".join(f"individual {n} : t" for n in written)
        body += "\nproperty z000 = z000"
        flat = flatten_symbols(_parser_rows(body))
        invented = [
            fs.qualified_name for fs in flat if _COUNTER.search(fs.qualified_name)
        ]
        assert len(invented) == 1
        cut = {fs.qualified_name for fs in search_symbols(flat, "")}
        assert len(cut) == MAX_RESULTS
        assert invented[0] not in cut
        assert cut <= set(written) | {"t"}
