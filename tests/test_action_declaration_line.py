"""Every declared action's symbol sits on its own declaration line.

Ivy's parser gives an action declaration its body's line whenever the body carries
one, and a one-statement body carries that statement's line, so Tier 1 placed such
an action one to five lines below its ``action`` keyword. An object or variant
member carries no line at all, and the keyword scan then took the first same-named
declaration in the file, piling sibling objects' actions onto one line. Tier 1 now
reads the line from the lexer's tokens: the nearest ``action``/``method`` token at or
above the declaration's own line whose name ends in the action's leaf. Mixer rows
keep their lines, an instance expansion's row sits on its ``instance`` line, where
Ivy places it (engine-landing 416), and Tiers 2 and 3 already used the declaration
line.
"""

import re

import pytest
from lsprotocol.types import SymbolKind

from ivy_lsp.core.parsing import ast_to_symbols as ast_to_symbols_module
from ivy_lsp.core.parsing.ast_to_symbols import ast_to_symbols
from ivy_lsp.core.parsing.parser_session import IvyParserWrapper
from ivy_lsp.core.parsing.tiered_extractor import TieredExtractor
from ivy_lsp.core.parsing.token_stream import TokenStream, tokenize_ivy

HEAD = "#lang ivy1.7\ntype t\nindividual y:t\n"
FILENAME = "declaration_line.ivy"
ACTION_LINE = re.compile(r"^\s*(?:(?:export|import)\s+)?action\s+a\b")

# Forms whose Tier 1 row sat below its action line, by 1 to 3 lines.
SHIFTED = {
    "one statement on the next line": "action a(x:t) = {\n    y := x\n}",
    "returns, one statement": "action a(x:t) returns (r:t) = {\n    r := x\n}",
    "one statement with a trailing semicolon": "action a(x:t) = {\n    y := x;\n}",
    "a leading var": "action a(x:t) = {\n    var z := x;\n    y := z;\n    y := z\n}",
    "a blank and a comment line, then one statement": (
        "action a(x:t) = {\n\n    # note\n    y := x\n}"
    ),
    "one if statement": "action a(x:t) = {\n    if x = y {\n        y := x\n    }\n}",
    "a statement split over lines": "action a(x:t) = {\n    y :=\n        x\n}",
    "brace on its own line, two statements": (
        "action a(x:t) =\n{\n    y := x;\n    y := x\n}"
    ),
    "brace on its own line, one statement": "action a(x:t) =\n{\n    y := x\n}",
    "wrapped parameters, two statements": (
        "action a(x:t,\n         z:t) = {\n    y := x;\n    y := z\n}"
    ),
    "a native quote on the next line": "action a(x:t) = {\n    <<<\n    >>>\n}",
}

# Forms whose Tier 1 row already sat on its action line.
ALREADY_THERE = {
    "a declaration only": "action a(x:t)",
    "a one-line body": "action a(x:t) = { y := x }",
    "two statements": "action a(x:t) = {\n    y := x;\n    y := x\n}",
    "empty braces on the next line": "action a(x:t) = {\n}",
    "an object member, one statement": (
        "object o = {\n    action a(x:t) = {\n        y := x\n    }\n}"
    ),
}

SIBLINGS = (
    "object frame = {\n    type this\n"
    "    object ack = {\n        variant this of frame = struct { }\n"
    "        action handle(f:this) = {\n            y := y\n        }\n    }\n"
    "    object ping = {\n        variant this of frame = struct { }\n"
    "        action handle(f:this) = {\n            y := y\n        }\n    }\n}"
)

# Two same-file modules declare ``a``, and ``o`` instantiates the second one.
TWO_MODULES = (
    "module m1 = {\n    action a(x:t) = {\n        y := x\n    }\n}\n"
    "module m2 = {\n    action a(x:t) = {\n        y := x\n    }\n}\n"
    "instance o : m2"
)


def _source(body):
    return HEAD + body + "\n"


def _tier1(source):
    result = IvyParserWrapper().parse(source, FILENAME)
    assert result.success, f"Parse failed: {result.errors}"
    return ast_to_symbols(result.ast, FILENAME, source)


def _rows(symbols, prefix=""):
    """Yield ``(qualified name, symbol)`` for every row, children included."""
    for sym in symbols:
        name = f"{prefix}.{sym.name}" if prefix else sym.name
        yield name, sym
        yield from _rows(sym.children, name)


def _action_line(source):
    return next(
        i for i, line in enumerate(source.split("\n")) if ACTION_LINE.match(line)
    )


def _lines_of(symbols, qualified, kind=None):
    return sorted(
        sym.range[0]
        for name, sym in _rows(symbols)
        if name == qualified and (kind is None or sym.kind == kind)
    )


class TestTier1DeclarationLine:
    """Tier 1 puts a declared action's row on the line of its own keyword."""

    @pytest.mark.parametrize("body", SHIFTED.values(), ids=list(SHIFTED))
    def test_a_shifted_form_moves_to_its_action_line(self, body):
        source = _source(body)
        rows = _tier1(source)
        assert _lines_of(rows, "a", SymbolKind.Method) == [_action_line(source)]

    @pytest.mark.parametrize("body", ALREADY_THERE.values(), ids=list(ALREADY_THERE))
    def test_a_form_already_on_its_action_line_stays(self, body):
        source = _source(body)
        rows = _tier1(source)
        qualified = "o.a" if body.startswith("object") else "a"
        assert _lines_of(rows, qualified, SymbolKind.Method) == [_action_line(source)]

    def test_a_moved_row_spans_its_whole_declaration_line(self):
        source = _source(SHIFTED["one statement on the next line"])
        rows = _tier1(source)
        line = _action_line(source)
        width = len(source.split("\n")[line])
        assert [
            sym.range
            for name, sym in _rows(rows)
            if name == "a" and sym.kind == SymbolKind.Method
        ] == [(line, 0, line, width)]

    def test_both_rows_of_an_export_action_sit_on_its_declaration_line(self):
        source = _source("export action a(x:t) = {\n    y := x\n}")
        rows = _tier1(source)
        line = _action_line(source)
        assert _lines_of(rows, "a", SymbolKind.Method) == [line]
        assert _lines_of(rows, "a", SymbolKind.Event) == [line]

    def test_both_rows_of_an_import_action_stay_on_its_declaration_line(self):
        source = _source("import action a(x:t)")
        rows = _tier1(source)
        line = _action_line(source)
        assert _lines_of(rows, "a") == [line, line]

    def test_sibling_objects_actions_each_sit_on_their_own_line(self):
        source = _source(SIBLINGS)
        rows = _tier1(source)
        lines = source.split("\n")
        declared = [i for i, line in enumerate(lines) if "action handle" in line]
        assert len(declared) == 2
        assert _lines_of(rows, "frame.ack.handle", SymbolKind.Method) == [declared[0]]
        assert _lines_of(rows, "frame.ping.handle", SymbolKind.Method) == [declared[1]]


class TestTier1UnchangedRows:
    """Mixer rows, and a declaration no keyword matches, keep the lines they had."""

    def test_a_mixer_row_stays_on_its_after_line(self):
        source = _source("action a(x:t)\nafter a {\n    y := x\n}")
        rows = _tier1(source)
        after_line = source.split("\n").index("after a {")
        mixers = [
            sym.range[0]
            for name, sym in _rows(rows)
            if re.fullmatch(r"a\[after\d+\]", name)
        ]
        assert mixers == [after_line]
        assert _lines_of(rows, "a", SymbolKind.Method)[0] == _action_line(source)

    def test_a_declaration_with_no_matching_token_keeps_its_line(self, monkeypatch):
        source = _source(
            "action b(x:t) = {\n    y := x;\n    y := x\n}\n"
            "action a(x:t) = {\n    y := x\n}"
        )
        line_of_a = _action_line(source)
        full = tokenize_ivy(source, FILENAME)

        def truncated(text, filename="<string>"):
            # A lexer error ends the stream early; ``a``'s tokens are past it.
            kept = [tok for tok in full.tokens if tok.lineno - 1 < line_of_a]
            return TokenStream(tokens=kept, source=text, filename=filename)

        monkeypatch.setattr(
            ast_to_symbols_module, "tokenize_ivy", truncated, raising=False
        )
        rows = _tier1(source)
        assert _lines_of(rows, "a", SymbolKind.Method) == [line_of_a + 1]
        # ``b`` has two statements, so Ivy already stamps its keyword line, 3.
        assert _lines_of(rows, "b", SymbolKind.Method) == [3]


class TestTier1InstanceExpansionRows:
    """An instance expansion's row sits on Ivy's ``instance`` line.

    Ivy places a module copy's declaration on its ``instance`` line, and its row
    sits there (engine-landing 416), never on a module's ``action`` line.
    """

    def test_a_copys_row_sits_on_its_instance_line_when_two_modules_declare_the_leaf(
        self,
    ):
        source = _source(TWO_MODULES)
        rows = _tier1(source)
        # The ``instance o : m2`` line, where Ivy places the copy: neither module's
        # ``action a`` line, the first in the file (m1's, which the keyword scan
        # gave before 416) nor the nearest above (m2's).
        assert _lines_of(rows, "o.a", SymbolKind.Method) == [
            source.split("\n").index("instance o : m2")
        ]


class TestTiers2And3DeclarationLine:
    """Tiers 2 and 3 already use the declaration line (positive controls)."""

    @pytest.mark.parametrize("tier", [2, 3])
    @pytest.mark.parametrize(
        "body",
        list(SHIFTED.values()) + list(ALREADY_THERE.values())[:4],
        ids=list(SHIFTED) + list(ALREADY_THERE)[:4],
    )
    def test_the_lower_tiers_put_an_action_on_its_action_line(self, tier, body):
        source = _source(body)
        result = TieredExtractor().extract(source, FILENAME, force_tier=tier)
        assert result.tier_used == tier
        assert _lines_of(result.symbols, "a", SymbolKind.Method) == [
            _action_line(source)
        ]
