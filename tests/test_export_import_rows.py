"""Tiers 2 and 3 give an export or import the rows Tier 1 gives, and hover reads them.

``export action f`` and ``import action f`` declare an action and export or import it in
one statement, so Ivy's parser (Tier 1) gives two rows: the action's own ``Method`` row and
the export's or import's ``Event`` row, both named by the action and both on its ``action``
line. The lexer scan (Tier 2) gave one ``Event`` row named ``action`` and no ``Method`` row,
and named a dotted ``export frame.ack.handle`` by its first part; the regex tier (Tier 3)
gave no export or import row at all. Both now give Tier 1's rows: Tier 2 names and nests
them as Tier 1 does, a dotted one under the same-file row its prefix names, an instance's
included, and Tier 3 keeps every row a root, as it keeps every other. Hover reads
an ``Event`` row as its statement on every tier, and a lexer-scan action row, whose detail
is its source line, as Tier 1's action row reads.
"""

import re

import pytest
from lsprotocol.types import SymbolKind

from ivy_lsp.core.parsing.ast_to_symbols import ast_to_symbols
from ivy_lsp.core.parsing.parser_session import IvyParserWrapper
from ivy_lsp.core.parsing.tiered_extractor import TieredExtractor
from ivy_lsp.lsp import index_builder
from ivy_lsp.lsp.navigation.hover import format_hover_content

HEAD = "#lang ivy1.7\ntype t\nindividual y:t\n"
FILENAME = "export_import_rows.ivy"
M, E = SymbolKind.Method, SymbolKind.Event

FRAME = (
    "object frame = {\n    object ack = {\n        action handle(x:t) = {\n"
    "            y := x\n        }\n    }\n}"
)

# Each form, with its rows at Tier 3 as written: (name, kind), every one a root.
FORMS = {
    "export action, parameters and a body": (
        "export action send(x:t) = {\n    y := x\n}",
        [("send", M), ("send", E)],
    ),
    "export action, no parameters": ("export action go", [("go", M), ("go", E)]),
    "import action, parameters": (
        "import action recv(x:t)",
        [("recv", M), ("recv", E)],
    ),
    "import action, parameters and a body": (
        "import action recv(x:t) = {\n    y := x\n}",
        [("recv", M), ("recv", E)],
    ),
    "inside an object": (
        "object o = {\n    export action send(x:t) = {\n        y := x\n    }\n"
        "    import action recv(x:t)\n}",
        [("send", M), ("send", E), ("recv", M), ("recv", E)],
    ),
    "export split from its action over two lines": (
        "export\naction sp(x:t) = {\n    y := x\n}",
        [("sp", M), ("sp", E)],
    ),
    "import split from its action over two lines": (
        "import\naction rp(x:t)",
        [("rp", M), ("rp", E)],
    ),
    "a bare plain export and import": (
        "action f(x:t) = {\n    y := x\n}\nexport f\naction h(x:t)\nimport h",
        [("f", M), ("f", E), ("h", M), ("h", E)],
    ),
    "a dotted export of a same-file object declared before it": (
        FRAME + "\nexport frame.ack.handle",
        [("handle", M), ("frame.ack.handle", E)],
    ),
    "a dotted export of a same-file object declared after it": (
        "export frame.ack.handle\n" + FRAME,
        [("frame.ack.handle", E), ("handle", M)],
    ),
    "a dotted export of an object declared elsewhere": (
        "export other.thing",
        [("other.thing", E)],
    ),
    "a dotted import and export of a same-file instance": (
        "instance lower : m\nimport lower.send\nexport lower.recv",
        [("lower.send", E), ("lower.recv", E)],
    ),
}

# What an Event row's hover reads, by tier where the tiers differ: Tier 1 qualifies a
# name inside an object, as its stored detail does.
EVENT_HOVER = {
    "export action, parameters and a body": {"send": "export send"},
    "export action, no parameters": {"go": "export go"},
    "import action, parameters": {"recv": "import recv"},
    "import action, parameters and a body": {"recv": "import recv"},
    "inside an object": {
        "send": {1: "export o.send", 2: "export send", 3: "export send"},
        "recv": {1: "import o.recv", 2: "import recv", 3: "import recv"},
    },
    "export split from its action over two lines": {"sp": "export sp"},
    "import split from its action over two lines": {"rp": "import rp"},
    "a bare plain export and import": {"f": "export f", "h": "import h"},
    "a dotted export of a same-file object declared before it": {
        "frame.ack.handle": "export frame.ack.handle"
    },
    "a dotted export of a same-file object declared after it": {
        "frame.ack.handle": "export frame.ack.handle"
    },
    "a dotted export of an object declared elsewhere": {
        "other.thing": "export other.thing"
    },
    "a dotted import and export of a same-file instance": {
        "lower.send": "import lower.send",
        "lower.recv": "export lower.recv",
    },
}


def _source(body):
    return HEAD + body + "\n"


def _tier1(source):
    result = IvyParserWrapper().parse(source, FILENAME)
    assert result.success, f"Parse failed: {result.errors}"
    return ast_to_symbols(result.ast, FILENAME, source)


def _lower(source, tier):
    result = TieredExtractor().extract(source, FILENAME, force_tier=tier)
    assert result.tier_used == tier
    return result.symbols


def _walk(symbols, prefix=""):
    """Yield ``(qualified name, symbol)`` for every row, children included."""
    for sym in symbols:
        name = f"{prefix}.{sym.name}" if prefix else sym.name
        yield name, sym
        yield from _walk(sym.children, name)


def _rows(symbols):
    """The action and export rows, as sorted ``(qualified name, kind, line)``."""
    return sorted(
        (name, sym.kind, sym.range[0])
        for name, sym in _walk(symbols)
        if sym.kind in (M, E)
    )


def _nesting(symbols, parents=()):
    """The action and export rows, as sorted ``(parent chain, name, kind, line)``.

    ``_rows``' qualified names read a whole ``lower.send`` at the root and a ``send``
    under ``lower`` alike; this tells them apart.
    """
    found = []
    for sym in symbols:
        if sym.kind in (M, E):
            found.append((parents, sym.name, sym.kind, sym.range[0]))
        found.extend(_nesting(sym.children, parents + (sym.name,)))
    return sorted(found)


def _sig(sym):
    return format_hover_content(sym).split("\n")[1]


def _event_hover(form, name, tier):
    want = EVENT_HOVER[form][name]
    return want[tier] if isinstance(want, dict) else want


def _action_line(source, leaf):
    pattern = re.compile(rf"^\s*(?:(?:export|import)\s+)?action\s+{re.escape(leaf)}\b")
    return next(i for i, line in enumerate(source.split("\n")) if pattern.match(line))


class TestTier1Control:
    """Tier 1's rows, the control the lower tiers are compared with (unchanged)."""

    def test_an_export_action_gives_a_method_and_an_event_row_on_its_line(self):
        source = _source(FORMS["export action, parameters and a body"][0])
        line = _action_line(source, "send")
        assert _rows(_tier1(source)) == [("send", M, line), ("send", E, line)]

    def test_a_split_export_puts_both_rows_on_the_action_line(self):
        source = _source(FORMS["export split from its action over two lines"][0])
        line = _action_line(source, "sp")
        assert source.split("\n")[line - 1] == "export"
        assert _rows(_tier1(source)) == [("sp", M, line), ("sp", E, line)]

    @pytest.mark.parametrize(
        "form",
        [
            "a dotted export of a same-file object declared before it",
            "a dotted export of a same-file object declared after it",
        ],
    )
    def test_a_dotted_export_nests_under_its_same_file_object(self, form):
        rows = _tier1(_source(FORMS[form][0]))
        events = [(name, sym.name) for name, sym in _walk(rows) if sym.kind == E]
        assert events == [("frame.ack.handle", "handle")]

    def test_a_dotted_export_of_an_object_declared_elsewhere_stays_whole(self):
        rows = _tier1(
            _source(FORMS["a dotted export of an object declared elsewhere"][0])
        )
        assert [(sym.name, sym.kind) for sym in rows if sym.kind == E] == [
            ("other.thing", E)
        ]


class TestTier2GivesTier1sRows:
    """The lexer scan names, kinds, places and nests every row as Tier 1 does."""

    @pytest.mark.parametrize("form", list(FORMS), ids=list(FORMS))
    def test_tier_2_rows_equal_tier_1s(self, form):
        source = _source(FORMS[form][0])
        assert _rows(_lower(source, 2)) == _rows(_tier1(source))

    @pytest.mark.parametrize("form", list(FORMS), ids=list(FORMS))
    def test_tier_2_nests_every_row_under_tier_1s_parents(self, form):
        source = _source(FORMS[form][0])
        assert _nesting(_lower(source, 2)) == _nesting(_tier1(source))

    @pytest.mark.parametrize("form", list(FORMS), ids=list(FORMS))
    def test_no_tier_2_row_is_named_action(self, form):
        source = _source(FORMS[form][0])
        assert [n for n, s in _walk(_lower(source, 2)) if s.name == "action"] == []

    def test_a_dotted_export_nests_by_its_leaf_under_its_object(self):
        source = _source(
            FORMS["a dotted export of a same-file object declared after it"][0]
        )
        (event,) = [
            (name, sym) for name, sym in _walk(_lower(source, 2)) if sym.kind == E
        ]
        assert event[0] == "frame.ack.handle"
        assert event[1].name == "handle"

    def test_an_event_row_keeps_its_source_line_as_detail(self):
        source = _source(FORMS["export action, parameters and a body"][0])
        details = {sym.kind: sym.detail for _, sym in _walk(_lower(source, 2))}
        assert details[E] == "export action send(x:t) = {"
        assert details[M] == "export action send(x:t) = {"


class TestTier3GivesEveryRowFlat:
    """The regex tier gives every export and import its rows, each one a root."""

    @pytest.mark.parametrize("form", list(FORMS), ids=list(FORMS))
    def test_tier_3_rows_as_written_on_tier_1s_lines(self, form):
        body, written = FORMS[form]
        source = _source(body)
        rows = _lower(source, 3)
        flat = [(sym.name, sym.kind) for sym in rows if sym.kind in (M, E)]
        assert sorted(flat) == sorted(written)
        assert all(not sym.children for sym in rows if sym.kind in (M, E))
        assert sorted((kind, line) for _, kind, line in _rows(rows)) == sorted(
            (kind, line) for _, kind, line in _rows(_tier1(source))
        )

    def test_an_event_row_reads_its_statement_as_detail(self):
        source = _source(FORMS["a bare plain export and import"][0])
        events = {sym.name: sym.detail for sym in _lower(source, 3) if sym.kind == E}
        assert events == {"f": "export f", "h": "import h"}


class TestHover:
    """An Event row reads as its statement; a lexer-scan action row as Tier 1's."""

    @pytest.mark.parametrize("tier", [1, 2, 3])
    @pytest.mark.parametrize("form", list(FORMS), ids=list(FORMS))
    def test_an_event_row_reads_as_its_statement(self, form, tier):
        source = _source(FORMS[form][0])
        rows = _tier1(source) if tier == 1 else _lower(source, tier)
        got = {
            name.removeprefix("o."): _sig(sym)
            for name, sym in _walk(rows)
            if sym.kind == E
        }
        assert set(got) == set(EVENT_HOVER[form])
        assert got == {name: _event_hover(form, name, tier) for name in got}

    @pytest.mark.parametrize("tier", [2, 3])
    @pytest.mark.parametrize("form", list(FORMS), ids=list(FORMS))
    def test_a_lower_tier_action_row_reads_as_tier_1s(self, form, tier):
        source = _source(FORMS[form][0])
        tier1 = {
            name: _sig(sym) for name, sym in _walk(_tier1(source)) if sym.kind == M
        }
        lower = {
            name: _sig(sym)
            for name, sym in _walk(_lower(source, tier))
            if sym.kind == M
        }
        if tier == 3:
            # Tier 3's names are as written; compare by leaf.
            tier1 = {name.rsplit(".", 1)[-1]: sig for name, sig in tier1.items()}
        assert lower == tier1

    @pytest.mark.parametrize(
        "body, want",
        [
            (
                "action a(x:t) returns (r:t) = {\n    r := x\n}",
                "action a(x:t) returns (r:t)",
            ),
            ("import action b(host:t,src:t, dst:t)", "action b(host:t, src:t, dst:t)"),
            ("action c = {\n    y := y\n}", "action c"),
        ],
    )
    def test_a_tier_2_action_row_reads_its_signature(self, body, want):
        source = _source(body)
        (sym,) = [s for _, s in _walk(_lower(source, 2)) if s.kind == M]
        assert _sig(sym) == want
        (tier1,) = [s for _, s in _walk(_tier1(source)) if s.kind == M]
        assert _sig(tier1) == want


def test_the_stored_index_format_records_the_export_rows():
    """Format 9 is the first at which a lower tier stores an export's own rows."""
    assert index_builder.INDEX_FORMAT_VERSION >= 9
    with open(index_builder.__file__) as fh:
        history = fh.read()
    assert re.search(
        r"^# 9: a file stored below Tier 1 gives an ``export action``", history, re.M
    )
