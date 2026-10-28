"""The model converter takes a node's kind from the row's declaration keyword.

Each reading (Ivy's parser, the lexer scan, the regular-expression scan) records the
keyword a declaration is written with; the converter makes the semantic model's node
from it. ``relation`` and ``function`` keep their kind at every arity; ``individual``,
``parameter`` and ``var`` make an individual; ``definition`` and ``derived`` a
function; ``object``, ``module``, ``isolate`` and ``instance`` their own kinds;
``type`` and ``alias`` a type node. A monitor's (``before``, ``after``, ``around``) or
an ``implement``'s own row, named by the action it watches, makes no node; the action
Ivy's parser generates for its body (``send[after3]``) keeps one.

The detail is read by the reading that made the rows: Ivy's parser's shape
(``(X:t) : t``), or the lexer scan's source line, read with the declaration patterns
only when the line states the row's declaration and only where its brackets close. A
function records its range sort as its return sort; a relation records none; an
action keeps its return as written. A node's arity is the number of parameters read.
A row whose reading recorded no keyword converts as it always has.

The ``RETURNS_TYPE`` edge reads the sort after a return clause's last colon, and the
hover the model answers when no row does writes Ivy's syntax.
"""

import os
import re
from unittest.mock import MagicMock

import pytest
from lsprotocol import types as lsp
from lsprotocol.types import SymbolKind

from ivy_lsp.core.parsing.ast_to_symbols import ast_to_symbols
from ivy_lsp.core.parsing.parser_session import IvyParserWrapper
from ivy_lsp.core.parsing.symbol_to_model import populate_model_from_symbols
from ivy_lsp.core.parsing.symbols import IvySymbol
from ivy_lsp.core.parsing.tiered_extractor import TieredExtractor
from ivy_lsp.core.patterns import MIXER_NAME_RE
from ivy_lsp.core.semantic.edges import SemanticEdgeType
from ivy_lsp.core.semantic.model import SemanticModel
from ivy_lsp.core.semantic.model_builder import build_semantic_model
from ivy_lsp.core.semantic.nodes import SymbolNode, TypeNode
from ivy_lsp.lsp.navigation.hover import get_hover_info

pytestmark = pytest.mark.unit

HEAD = "#lang ivy1.7\ntype t\n"
FILENAME = "model_converter_keywords.ivy"
PARSER, LEXER_SCAN, REGULAR_EXPRESSION_SCAN = 1, 2, 3

# Ivy's process-wide counters, read as N: ``def4`` is ``defN``, ``s[after5]`` is
# ``s[afterN]``.
_COUNTED = re.compile(r"^def\d+$")


def _counted(name):
    mixer = MIXER_NAME_RE.match(name)
    if mixer:
        return f"{mixer.group(1)}[{mixer.group(2)}N]"
    return "defN" if _COUNTED.match(name) else name


def _rows(body, tier):
    source = HEAD + body + "\n"
    if tier == PARSER:
        result = IvyParserWrapper().parse(source, FILENAME)
        assert result.success, f"Parse failed: {result.errors}"
        return ast_to_symbols(result.ast, FILENAME, source)
    result = TieredExtractor().extract(source, FILENAME, force_tier=tier)
    assert result.tier_used == tier
    return result.symbols


def _model(rows, tier):
    model = SemanticModel()
    populate_model_from_symbols(model, rows, FILENAME, tier_used=tier)
    return model


def _nodes(model, name):
    return [
        node
        for cls in (SymbolNode, TypeNode)
        for node in model.get_nodes_by_type(cls)
        if _counted(node.name) == name
    ]


def _read(node):
    if isinstance(node, TypeNode):
        return ("type", node.is_enum, node.variants, node.sort_name)
    return (node.kind, node.params, node.return_sort, node.sort_name, node.arity)


def _symbol(kind, params=(), returns=None, sort=None):
    return (kind, list(params), returns, sort, len(params))


def _type(is_enum=False, variants=(), sort=None):
    return ("type", is_enum, list(variants), sort)


# (body, name, {reading: what its node reads}); a reading with no row is left out.
CASES = {
    "a relation": (
        "relation r(X:t)",
        "r",
        dict.fromkeys(
            (PARSER, LEXER_SCAN, REGULAR_EXPRESSION_SCAN),
            _symbol("relation", ["X:t"]),
        ),
    ),
    "a 0-ary relation": (
        "relation z",
        "z",
        dict.fromkeys(
            (PARSER, LEXER_SCAN, REGULAR_EXPRESSION_SCAN), _symbol("relation")
        ),
    ),
    "a relation continued on the next line": (
        "relation r2(X:t,\n    Y:t)",
        "r2",
        {
            PARSER: _symbol("relation", ["X:t", "Y:t"]),
            LEXER_SCAN: _symbol("relation"),
            REGULAR_EXPRESSION_SCAN: _symbol("relation", ["X:t", "Y:t"]),
        },
    ),
    "a function": (
        "function f(X:t) : t",
        "f",
        dict.fromkeys(
            (PARSER, LEXER_SCAN, REGULAR_EXPRESSION_SCAN),
            _symbol("function", ["X:t"], "t"),
        ),
    ),
    "a 0-ary function": (
        "function k : t",
        "k",
        dict.fromkeys(
            (PARSER, LEXER_SCAN, REGULAR_EXPRESSION_SCAN),
            _symbol("function", returns="t"),
        ),
    ),
    "a boolean function of two": (
        "function g2(X:t, Y:t) : bool",
        "g2",
        dict.fromkeys(
            (PARSER, LEXER_SCAN, REGULAR_EXPRESSION_SCAN),
            _symbol("function", ["X:t", "Y:t"], "bool"),
        ),
    ),
    "an individual": (
        "individual y : t",
        "y",
        dict.fromkeys(
            (PARSER, LEXER_SCAN, REGULAR_EXPRESSION_SCAN),
            _symbol("individual", sort="t"),
        ),
    ),
    "an individual with parameters": (
        "individual ip(X:t) : bool",
        "ip",
        {
            PARSER: _symbol("individual", ["X:t"], sort="bool"),
            LEXER_SCAN: _symbol("individual", ["X:t"], sort="bool"),
            REGULAR_EXPRESSION_SCAN: _symbol("individual", sort="bool"),
        },
    ),
    "a parameter": (
        "parameter p : t",
        "p",
        dict.fromkeys((PARSER, LEXER_SCAN), _symbol("individual", sort="t")),
    ),
    "a parameter with a default": (
        "parameter q : bool = true",
        "q",
        dict.fromkeys((PARSER, LEXER_SCAN), _symbol("individual", sort="bool")),
    ),
    "a var": (
        "var v : t",
        "v",
        dict.fromkeys((PARSER, LEXER_SCAN), _symbol("individual", sort="t")),
    ),
    "a relation with a body": (
        "relation rr(X:t) = X = X",
        "rr",
        {
            PARSER: _symbol("function"),
            LEXER_SCAN: _symbol("function", ["X:t"]),
            REGULAR_EXPRESSION_SCAN: _symbol("function", ["X:t"]),
        },
    ),
    "a function with a body": (
        "function ff(X:t) : t = X",
        "ff",
        {
            PARSER: _symbol("function"),
            LEXER_SCAN: _symbol("function", ["X:t"], "t"),
            REGULAR_EXPRESSION_SCAN: _symbol("function", ["X:t"], "t"),
        },
    ),
    "a definition, by Ivy's parser": (
        "definition dd(X:t) = X",
        "defN",
        {PARSER: _symbol("function")},
    ),
    "a definition, by the lexer scan": (
        "definition dd(X:t) = X",
        "dd",
        {LEXER_SCAN: _symbol("function", ["X:t"])},
    ),
    "an alias": (
        "alias a = t",
        "a",
        {PARSER: _type(), LEXER_SCAN: _type(sort="t")},
    ),
    "an enum": (
        "type c = {red, blue}",
        "c",
        dict.fromkeys(
            (PARSER, LEXER_SCAN, REGULAR_EXPRESSION_SCAN),
            _type(True, ["red", "blue"]),
        ),
    ),
    "an enum continued on the next line": (
        "type c2 = {\n    green, white\n}",
        "c2",
        {
            PARSER: _type(True, ["green", "white"]),
            LEXER_SCAN: _type(True),
            REGULAR_EXPRESSION_SCAN: _type(True, ["green", "white"]),
        },
    ),
    "a struct": (
        "type s = struct {\n    f : t\n}",
        "s",
        dict.fromkeys((PARSER, LEXER_SCAN, REGULAR_EXPRESSION_SCAN), _type()),
    ),
    "an action": (
        "action s1(x:t) returns (ok:bool) = {\n}",
        "s1",
        dict.fromkeys(
            (PARSER, LEXER_SCAN, REGULAR_EXPRESSION_SCAN),
            _symbol("action", ["x:t"], "ok:bool"),
        ),
    ),
    "an action returning only": (
        "action s3 returns (n:t) = {\n}",
        "s3",
        dict.fromkeys(
            (PARSER, LEXER_SCAN, REGULAR_EXPRESSION_SCAN),
            _symbol("action", returns="n:t"),
        ),
    ),
    "an exported action": (
        "export action ea(x:t)",
        "ea",
        dict.fromkeys(
            (PARSER, LEXER_SCAN, REGULAR_EXPRESSION_SCAN), _symbol("action", ["x:t"])
        ),
    ),
    "an object": (
        "object o = {\n    individual oi : t\n}",
        "o",
        dict.fromkeys((PARSER, LEXER_SCAN, REGULAR_EXPRESSION_SCAN), _symbol("object")),
    ),
    "a module": (
        "module mm(u) = {\n    individual w : u\n}",
        "mm",
        dict.fromkeys((PARSER, LEXER_SCAN, REGULAR_EXPRESSION_SCAN), _symbol("module")),
    ),
    "an instance": (
        "module m = {\n    individual mi : t\n}\ninstance i : m",
        "i",
        dict.fromkeys((PARSER, LEXER_SCAN), _symbol("instance")),
    ),
    "an isolate": (
        "isolate iso = {\n    individual w2 : t\n}",
        "iso",
        dict.fromkeys(
            (PARSER, LEXER_SCAN, REGULAR_EXPRESSION_SCAN), _symbol("isolate")
        ),
    ),
    "a monitored action": (
        "action s2(x:t) = {\n}\nafter s2 {\n}",
        "s2",
        dict.fromkeys((PARSER, LEXER_SCAN), _symbol("action", ["x:t"])),
    ),
    "an implemented action": (
        "action s4(x:t)\nimplement s4 {\n}",
        "s4",
        dict.fromkeys((PARSER, LEXER_SCAN), _symbol("action", ["x:t"])),
    ),
    "an action in an object, monitored": (
        "object o = {\n    action c(x:t)\n}\nafter o.c {\n}",
        "c",
        dict.fromkeys((PARSER, LEXER_SCAN), _symbol("action", ["x:t"])),
    ),
}


def _cases():
    return pytest.mark.parametrize(
        "body, name, tier, want",
        [
            pytest.param(body, name, tier, want, id=f"{case}-tier{tier}")
            for case, (body, name, wants) in CASES.items()
            for tier, want in wants.items()
        ],
    )


class TestEachKeywordOnEachReading:
    """One node per declaration, its kind from the keyword, its parts from the detail."""

    @_cases()
    def test_the_node_reads_as_its_declaration(self, body, name, tier, want):
        (node,) = _nodes(_model(_rows(body, tier), tier), name)
        assert _read(node) == want

    def test_a_dotted_alias_sort_is_read_whole_from_the_lexer_scan(self):
        rows = _rows("object ip = {\n    type addr\n}\nalias b = ip.addr", LEXER_SCAN)
        (node,) = _nodes(_model(rows, LEXER_SCAN), "b")
        assert _read(node) == _type(sort="ip.addr")


class TestMonitorRows:
    """A monitor's or an implement's own row makes no node; its generated body does."""

    def test_the_generated_body_of_an_after_keeps_its_node(self):
        model = _model(_rows("action s2(x:t) = {\n}\nafter s2 {\n}", PARSER), PARSER)
        (body,) = _nodes(model, "s2[afterN]")
        assert _read(body) == _symbol("action", ["x:t"])

    def test_the_generated_body_of_an_implement_keeps_its_node(self):
        model = _model(_rows("action s4(x:t)\nimplement s4 {\n}", PARSER), PARSER)
        (body,) = _nodes(model, "s4[implementN]")
        assert body.kind == "action"

    def test_the_halves_of_an_around_make_no_node_of_their_own(self):
        body = (
            "individual z : t\nobject o = {\n    action c(x:t)\n}\n"
            "around o.c {\n    z := x;\n    ...\n    z := x\n}"
        )
        model = _model(_rows(body, PARSER), PARSER)
        (action,) = _nodes(model, "c")
        assert (action.qualified_name, action.line) == ("o.c", 5)

    def test_an_own_row_marked_synthetic_still_makes_no_node(self):
        # Ivy's parser marks a monitor on a parameterized instance's action
        # synthetic; the own row is told by its name, never by that flag.
        row = IvySymbol(
            name="vector[t].get",
            kind=SymbolKind.Method,
            range=(9, 0, 9, 30),
            detail="after vector[t].get",
            file_path=FILENAME,
            synthetic=True,
            decl_keyword="after",
        )
        assert _nodes(_model([row], PARSER), "vector[t].get") == []

    def test_a_generated_body_not_marked_synthetic_keeps_its_node(self):
        row = IvySymbol(
            name="s[after3]",
            kind=SymbolKind.Method,
            range=(9, 0, 9, 30),
            detail="(x:t)",
            file_path=FILENAME,
            synthetic=False,
            decl_keyword="after",
        )
        (node,) = _nodes(_model([row], PARSER), "s[afterN]")
        assert _read(node) == _symbol("action", ["x:t"])

    def test_an_action_sharing_its_line_with_its_implement_keeps_its_parameters(self):
        # The rows Ivy's parser stores for an action a library module declares, on the
        # line of the instance that places it (minip's ivy_ping_server_behavior.ivy:47).
        def row(keyword, detail):
            return IvySymbol(
                name="write",
                kind=SymbolKind.Method,
                range=(46, 0, 46, 60),
                detail=detail,
                file_path=FILENAME,
                decl_keyword=keyword,
            )

        rows = [
            row("action", "(d:stream_data)"),
            row("before", "before http_response_file.write"),
            row("implement", "implement http_response_file.write"),
        ]
        (node,) = _nodes(_model(rows, PARSER), "write")
        assert _read(node) == _symbol("action", ["d:stream_data"])


class TestTheLexerLine:
    """The lexer scan's source line is read only when it states the row's declaration."""

    def test_a_row_nested_on_its_parents_line_reads_no_parameters(self):
        rows = _rows("object o = { relation q(X:t) }", LEXER_SCAN)
        (node,) = _nodes(_model(rows, LEXER_SCAN), "q")
        assert (node.qualified_name, _read(node)) == ("o.q", _symbol("relation"))


class TestARowWithNoKeyword:
    """A row whose reading recorded no keyword converts as it always has."""

    def _node(self, keyword):
        row = IvySymbol(
            name="r",
            kind=SymbolKind.Function,
            range=(2, 0, 2, 20),
            detail="(X:t) : bool",
            file_path=FILENAME,
            decl_keyword=keyword,
        )
        (node,) = _nodes(_model([row], PARSER), "r")
        return node

    def test_the_kind_is_read_from_the_detail_as_before(self):
        assert _read(self._node(None)) == ("action", ["X:t"], None, None, 0)

    def test_the_same_row_with_its_keyword_reads_as_a_relation(self):
        assert _read(self._node("relation")) == _symbol("relation", ["X:t"])


def _built(tmp_path, body):
    """A model built the way a Language Server builds one, with Ivy's parser."""
    path = tmp_path / FILENAME
    path.write_text(HEAD + body + "\n")
    model = build_semantic_model(
        str(tmp_path),
        lambda root: [FILENAME],
        include_resolver=lambda name, from_file: None,
    )
    assert model is not None
    return model, str(path)


def _edges(model, node, edge_type):
    return [target for kind, target in model.get_outgoing(node.id) if kind == edge_type]


class TestEdges:
    """RETURNS_TYPE reads the sort after the clause's last colon; MONITORS stays."""

    def test_an_undotted_return_sort_gets_its_edge(self, tmp_path):
        model, path = _built(
            tmp_path,
            "type endpoint_id\naction send(x:t) returns (pid:endpoint_id) = {\n}",
        )
        (send,) = _nodes(model, "send")
        assert _edges(model, send, SemanticEdgeType.RETURNS_TYPE) == [
            f"{path}:3:endpoint_id:type"
        ]

    def test_a_functions_range_sort_gets_its_edge(self, tmp_path):
        model, path = _built(tmp_path, "function f(X:t) : t")
        (f,) = _nodes(model, "f")
        assert _edges(model, f, SemanticEdgeType.RETURNS_TYPE) == [f"{path}:2:t:type"]

    def test_a_dotted_return_sort_keeps_its_edge(self, tmp_path):
        model, path = _built(
            tmp_path,
            "object packet = {\n    type quic_packet\n}\n"
            "action recv returns (ppkt:packet.quic_packet) = {\n}",
        )
        (recv,) = _nodes(model, "recv")
        assert _edges(model, recv, SemanticEdgeType.RETURNS_TYPE) == [
            f"{path}:4:packet.quic_packet:type"
        ]

    def test_an_aliased_sort_gets_its_parameter_edge(self, tmp_path):
        model, path = _built(tmp_path, "alias aid = t\naction a(x:aid)")
        (action,) = _nodes(model, "a")
        assert _edges(model, action, SemanticEdgeType.HAS_PARAM) == [
            f"{path}:3:aid:type"
        ]

    def test_a_generated_body_still_monitors_its_action(self, tmp_path):
        model, path = _built(tmp_path, "action send(x:t) = {\n}\nafter send {\n}")
        (send,) = _nodes(model, "send")
        (body,) = _nodes(model, "send[afterN]")
        assert send.line == 3
        assert _edges(model, body, SemanticEdgeType.MONITORS) == [send.id]

    def test_an_object_contains_its_action_not_a_monitor_of_it(self, tmp_path):
        model, path = _built(
            tmp_path, "object o = {\n    action c(x:t)\n}\nafter o.c {\n}"
        )
        (o,) = _nodes(model, "o")
        assert _edges(model, o, SemanticEdgeType.CONTAINS) == [f"{path}:4:o.c:symbol"]


def _fallback_hover(body, word):
    """The hover the model answers when no row of the indexer's does."""
    rows = _rows(body, PARSER)
    model = _model(rows, PARSER)
    indexer = MagicMock()
    indexer.lookup_symbol.return_value = []
    source_lines = (HEAD + body).splitlines()
    whole = re.compile(rf"\b{re.escape(word)}\b")
    (line,) = [n for n, text in enumerate(source_lines) if whole.search(text)]
    column = whole.search(source_lines[line]).start()
    hover = get_hover_info(
        indexer,
        os.path.abspath(FILENAME),
        lsp.Position(line=line, character=column),
        source_lines,
        semantic_model=model,
    )
    assert hover is not None
    return hover.contents.value


class TestHoverFromTheModel:
    """The model's hover writes Ivy's syntax per kind."""

    def test_an_action_writes_its_returns(self):
        value = _fallback_hover(
            "type endpoint_id\naction send(x:t) returns (pid:endpoint_id) = {\n}",
            "send",
        )
        assert "action send(x:t) returns (pid:endpoint_id)\n" in value

    def test_a_function_writes_its_range_and_its_enrich_lines(self):
        value = _fallback_hover("function f(X:t) : t", "f")
        assert "function f(X:t) : t\n" in value
        assert "*Params:* `(X:t)`" in value
        assert "*Returns:* `t`" in value

    def test_an_individual_writes_its_sort(self):
        value = _fallback_hover("individual y : t", "y")
        assert "individual y : t\n" in value
