"""Navigation answers from the file scope first (engine-landing 392, 389's rulings).

The **file scope** of a file is the files of every test scope that includes it; for
a file no test includes, the file and the files its includes reach. A layer is
related to the file's when it is the file's own, one it depends on, or one that
depends on it, ``depends_on`` read transitively both ways.

Hover answers with the word's row when any row of it lies in the file scope (R2);
else a model node in the file scope; else a library declaration; else a row, then
a node, outside the file scope in a related layer, marked *Outside this file's
scope* (R1, R6). A row or node outside the file scope in an unrelated layer never
answers (R1, R9, R10). A dotted word's shorter suffixes answer only with a row in
the file scope (R3'); the lookup adds a name's nested rows in the file scope that a
top-level namesake elsewhere hides (R4); a reserved word takes no row but a
declaration on the cursor's line (R7). Call hierarchy walls without a marker (R5).
Definition and implementation list the first answering step's rows, never one
outside the file scope beside one inside it (R12-R14), and definition at in-scope
statement rows jumps where hover points (392's Q2).
"""

from __future__ import annotations

import threading
from types import SimpleNamespace

from lsprotocol import types as lsp
from lsprotocol.types import SymbolKind

from ivy_lsp.core.indexer.workspace_indexer import SymbolLocation, WorkspaceIndexer
from ivy_lsp.core.parsing.symbols import IvySymbol, SymbolTable
from ivy_lsp.core.semantic.model import SemanticModel
from ivy_lsp.core.semantic.nodes import SymbolNode
from ivy_lsp.lsp.navigation.call_hierarchy import prepare_call_hierarchy
from ivy_lsp.lsp.navigation.definition import goto_definition
from ivy_lsp.lsp.navigation.hover import get_hover_info
from ivy_lsp.lsp.navigation.implementation import goto_implementation

ROOT = "/w"
Q1, Q2, Q3 = "/w/quic/q1.ivy", "/w/quic/q2.ivy", "/w/quic/q3.ivy"
A1, A2 = "/w/apt/a1.ivy", "/w/apt/a2.ivy"
B1 = "/w/bgp/b1.ivy"
C1, C2 = "/w/coap/c1.ivy", "/w/coap/c2.ivy"
M1 = "/w/minip/m1.ivy"
LIB = "/w/ivy/include/1.7/ip.ivy"

# apt is built on quic, and apt_tests on apt; bgp, coap and minip on nothing.
LAYERS = {
    "quic": [],
    "apt": ["quic"],
    "apt_tests": ["apt"],
    "bgp": [],
    "coap": [],
    "minip": [],
}
FILE_LAYER = {
    Q1: "quic",
    Q2: "quic",
    Q3: "quic",
    A1: "apt",
    A2: "apt",
    B1: "bgp",
    C1: "coap",
    C2: "coap",
    M1: "minip",
}
MARKER = "*Outside this file's scope*"


class _Indexer:
    """An indexer over real rows, with the workspace indexer's own lookups."""

    lookup_symbol = WorkspaceIndexer.lookup_symbol
    get_symbols = WorkspaceIndexer.get_symbols
    lookup_all_symbols = WorkspaceIndexer.lookup_all_symbols

    def __init__(self, rows, scopes):
        self._symbol_table = SymbolTable()
        for row in rows:
            self._symbol_table.add_symbol(row)
        self._cache: dict = {}
        self._table_lock = threading.Lock()
        self._scopes = scopes
        self.workspace_root = ROOT
        self.resolver = SimpleNamespace(
            file_to_layer=dict(FILE_LAYER),
            layer_by_id={
                lid: SimpleNamespace(id=lid, depends_on=deps)
                for lid, deps in LAYERS.items()
            },
        )

    def get_scope_files_for_file(self, filepath):
        return set(self._scopes.get(filepath, ()))


class _Library:
    """Library declarations, found by the word's last part as ``LibraryLookup`` does."""

    def __init__(self, *rows):
        self._rows = rows

    def find(self, word, filepath, listed=()):
        last = word.split(".")[-1]
        return [
            SymbolLocation(symbol=r, filepath=r.file_path, range=r.range)
            for r in self._rows
            if r.name == last
        ]


def _row(path, line, name, kind=SymbolKind.Method, keyword="action", **extra):
    """A row of *name* in *path* starting on 0-based *line*."""
    return IvySymbol(
        name=name,
        kind=kind,
        range=(line, 0, line, 20),
        file_path=path,
        decl_keyword=keyword,
        **extra,
    )


def _monitor(path, line, name="send"):
    """An ``after`` block of *name*, as the fallback scanner writes it."""
    return _row(
        path, line, name, SymbolKind.Function, "after", detail=f"after {name}(x:t)"
    )


def _type(path, line, name):
    return _row(path, line, name, SymbolKind.Class, "type")


def _array_instance(path, line, *members):
    """An array instance's row, its *members* expanded at the ``instance`` line.

    As the stored rows of ``instance arr : array(idx,t)`` carry the module's
    ``action set`` and its monitors (394's F3); none by default but ``set``.
    """
    members = members or (_row(path, line, "set"),)
    return _row(path, line, "arr", SymbolKind.Variable, "instance", children=members)


# A `….set(…)` call: the word under the cursor is a bare `set` (394's Question).
SET_CALL = "    s := f(x).set(0, b);"


def _model(*nodes):
    """A model of action nodes, each (file, 1-based line, name)."""
    model = SemanticModel()
    for path, line, name in nodes:
        model.add_node(
            SymbolNode(
                id=f"{path}:{line}:{name}:symbol",
                name=name,
                qualified_name=name,
                kind="action",
                file=path,
                line=line,
            )
        )
    return model


def _at(text, word, line=4):
    """The position of *word*'s first character on 0-based *line*, and the lines."""
    return lsp.Position(line=line, character=text.index(word)), [""] * line + [text]


def _hover(indexer, path, text, word, line=4, model=None, library=None):
    position, lines = _at(text, word, line)
    hover = get_hover_info(
        indexer, path, position, lines, semantic_model=model, library=library
    )
    return None if hover is None else hover.contents.value


def _places(result):
    """Each location's file name and 0-based line."""
    if result is None:
        return []
    found = result if isinstance(result, list) else [result]
    return [(loc.uri.rsplit("/", 1)[-1], loc.range.start.line) for loc in found]


def _definition(indexer, path, text, word, model=None, library=None):
    position, lines = _at(text, word)
    return _places(
        goto_definition(
            indexer, path, position, lines, semantic_model=model, library=library
        )
    )


def _implementation(indexer, path, text, word):
    position, lines = _at(text, word)
    return _places(goto_implementation(indexer, path, position, lines))


class TestHoverFromTheFileScopeFirst:
    def test_an_unrelated_layers_row_outside_the_file_scope_is_no_answer(self):
        # 389's F3: the QPACK encoder's parameter `prefix` showed bgp's `type prefix`.
        indexer = _Indexer([_type(B1, 3, "prefix")], {C1: {C1}})

        assert _hover(indexer, C1, "    var p := prefix;", "prefix") is None

    def test_a_related_layers_row_outside_the_file_scope_is_marked(self):
        indexer = _Indexer([_type(A1, 3, "frame")], {Q1: {Q1}})

        value = _hover(indexer, Q1, "    var f : frame;", "frame")

        assert f"*Defined in: a1.ivy:4*\n{MARKER}" in value

    def test_a_row_in_the_file_scope_is_not_marked(self):
        indexer = _Indexer([_type(Q2, 3, "frame")], {Q1: {Q1, Q2}})

        value = _hover(indexer, Q1, "    var f : frame;", "frame")

        assert "*Defined in: q2.ivy:4*" in value
        assert MARKER not in value

    def test_an_in_scope_statement_row_shows_the_declaration_it_names_unmarked(self):
        rows = [_monitor(Q2, 3), _row(A1, 6, "send")]
        indexer = _Indexer(rows, {Q1: {Q1, Q2}})

        value = _hover(indexer, Q1, "    call send(x);", "send")

        assert "*Defined in: a1.ivy:7*" in value
        assert MARKER not in value

    def test_a_nested_declaration_in_scope_beats_a_hiding_top_level_namesake(self):
        # 389's F2: apt's own packet.ping_packet lost to minip's top-level ping_packet.
        nested = _type(A1, 5, "ping_packet")
        packet = _row(A1, 4, "packet", SymbolKind.Module, "object", children=[nested])
        indexer = _Indexer([packet, _type(M1, 13, "ping_packet")], {A1: {A1}})

        value = _hover(indexer, A1, "    var p : ping_packet;", "ping_packet", line=9)

        assert "*Defined in: a1.ivy:6*" in value

    def test_a_dotted_words_suffix_outside_the_file_scope_gives_way_to_the_library(
        self,
    ):
        # 389's F3, F4: coap's ip.endpoint showed apt's object, not the library's.
        endpoint = _row(A1, 48, "endpoint", SymbolKind.Module, "object")
        library = _Library(_row(LIB, 13, "endpoint", SymbolKind.Module, "object"))
        indexer = _Indexer([endpoint], {C1: {C1}})

        value = _hover(
            indexer, C1, "    var e : ip.endpoint;", "endpoint", library=library
        )

        assert "*Library declaration* in `ip.ivy`" in value
        assert "a1.ivy" not in value

    def test_a_dotted_words_suffix_outside_the_file_scope_is_never_the_answer(self):
        indexer = _Indexer([_type(A1, 3, "frame")], {Q1: {Q1}})

        assert _hover(indexer, Q1, "    var f : pkt.frame;", "frame") is None

    def test_a_dotted_words_suffix_in_the_file_scope_answers(self):
        indexer = _Indexer([_type(Q2, 3, "frame")], {Q1: {Q1, Q2}})

        value = _hover(indexer, Q1, "    var f : pkt.frame;", "frame")

        assert "*Defined in: q2.ivy:4*" in value

    def test_a_reserved_word_takes_no_row(self):
        # 389's F2: `this` showed coap's `type this`.
        indexer = _Indexer([_type(C2, 2, "this")], {C1: {C1, C2}})

        assert _hover(indexer, C1, "    var x : this;", "this") is None

    def test_a_reserved_words_declaration_on_the_cursor_line_shows(self):
        indexer = _Indexer([_type(C1, 4, "this")], {C1: {C1}})

        value = _hover(indexer, C1, "    type this", "this")

        assert "*Defined in: c1.ivy:5*" in value

    def test_an_array_instances_set_member_in_the_file_scope_answers(self):
        # 394's F1: Ivy's lexer reserves `set` in its default table only, never
        # at 1.7; the call answered nothing while the wall read that table.
        indexer = _Indexer([_array_instance(Q2, 3)], {Q1: {Q1, Q2}})

        value = _hover(indexer, Q1, SET_CALL, "set")

        assert "*Defined in: q2.ivy:4*" in value
        assert MARKER not in value

    def test_the_semantic_step_takes_a_node_in_the_file_scope(self):
        model = _model((B1, 4, "foo"), (Q2, 8, "foo"))
        indexer = _Indexer([], {Q1: {Q1, Q2}})

        value = _hover(indexer, Q1, "    call foo;", "foo", model=model)

        assert "*Defined in: q2.ivy:8*" in value
        assert "b1.ivy" not in value

    def test_a_node_in_the_file_scope_comes_before_a_related_row_outside_it(self):
        model = _model((Q2, 8, "foo"))
        indexer = _Indexer([_row(A1, 3, "foo")], {Q1: {Q1, Q2}})

        value = _hover(indexer, Q1, "    call foo;", "foo", model=model)

        assert "*Defined in: q2.ivy:8*" in value
        assert MARKER not in value

    def test_a_node_in_the_file_scope_comes_before_the_library(self):
        library = _Library(_row(LIB, 13, "foo"))
        indexer = _Indexer([], {Q1: {Q1, Q2}})

        value = _hover(
            indexer,
            Q1,
            "    call foo;",
            "foo",
            model=_model((Q2, 8, "foo")),
            library=library,
        )

        assert "*Defined in: q2.ivy:8*" in value
        assert "Library declaration" not in value

    def test_a_reserved_word_takes_no_node(self):
        indexer = _Indexer([], {C1: {C1, C2}})

        value = _hover(
            indexer, C1, "    var x : this;", "this", model=_model((C2, 3, "this"))
        )

        assert value is None

    def test_the_library_comes_before_a_related_row_outside_the_file_scope(self):
        endpoint = _row(A1, 48, "endpoint", SymbolKind.Module, "object")
        library = _Library(_row(LIB, 13, "endpoint", SymbolKind.Module, "object"))
        indexer = _Indexer([endpoint], {Q1: {Q1}})

        value = _hover(
            indexer, Q1, "    var e : endpoint;", "endpoint", library=library
        )

        assert "*Library declaration* in `ip.ivy`" in value

    def test_a_related_node_outside_the_file_scope_is_marked(self):
        indexer = _Indexer([], {Q1: {Q1}})

        value = _hover(
            indexer, Q1, "    call foo;", "foo", model=_model((A1, 8, "foo"))
        )

        assert f"*Defined in: a1.ivy:8*\n{MARKER}" in value

    def test_an_unrelated_node_outside_the_file_scope_is_no_answer(self):
        indexer = _Indexer([], {C1: {C1}})

        assert (
            _hover(indexer, C1, "    call foo;", "foo", model=_model((B1, 8, "foo")))
            is None
        )

    def test_a_relative_node_path_is_read_from_the_workspace_root(self):
        indexer = _Indexer([], {Q1: {Q1, Q2}})
        model = _model(("quic/q2.ivy", 8, "foo"))

        value = _hover(indexer, Q1, "    call foo;", "foo", model=model)

        assert "*Defined in: q2.ivy:8*" in value
        assert MARKER not in value


class TestCallHierarchyBehindTheWall:
    def test_prepares_no_item_for_a_row_behind_the_wall(self):
        indexer = _Indexer([_row(B1, 3, "send", SymbolKind.Function)], {C1: {C1}})
        position, lines = _at("    call send(x);", "send")

        assert prepare_call_hierarchy(indexer, C1, position, lines) is None

    def test_prepares_a_related_row_outside_the_file_scope(self):
        indexer = _Indexer([_row(A1, 3, "send", SymbolKind.Function)], {Q1: {Q1}})
        position, lines = _at("    call send(x);", "send")

        items = prepare_call_hierarchy(indexer, Q1, position, lines)

        assert [item.uri.rsplit("/", 1)[-1] for item in items] == ["a1.ivy"]

    def test_prepares_an_array_instances_set_member_in_the_file_scope(self):
        indexer = _Indexer([_array_instance(Q2, 3)], {Q1: {Q1, Q2}})
        position, lines = _at(SET_CALL, "set")

        items = prepare_call_hierarchy(indexer, Q1, position, lines)

        assert [item.uri.rsplit("/", 1)[-1] for item in items] == ["q2.ivy"]


class TestDefinitionFromTheFirstAnsweringStep:
    def test_lists_every_row_in_the_file_scope_and_none_outside(self):
        # 389's F10: a shared module's file scope crosses layers.
        rows = [_row(Q2, 3, "x"), _row(A2, 5, "x"), _row(Q3, 7, "x"), _row(B1, 9, "x")]
        indexer = _Indexer(rows, {Q1: {Q1, Q2, A2}})

        assert _definition(indexer, Q1, "    call x;", "x") == [
            ("q2.ivy", 3),
            ("a2.ivy", 5),
        ]

    def test_lists_the_library_only_when_no_row_is_in_the_file_scope(self):
        rows = [_row(Q2, 3, "endpoint", SymbolKind.Module, "object")]
        library = _Library(_row(LIB, 13, "endpoint", SymbolKind.Module, "object"))
        indexer = _Indexer(rows, {Q1: {Q1, Q2}})

        found = _definition(
            indexer, Q1, "    var e : endpoint;", "endpoint", library=library
        )

        assert found == [("q2.ivy", 3)]

    def test_lists_the_library_before_a_related_row_outside_the_file_scope(self):
        rows = [_row(A1, 48, "endpoint", SymbolKind.Module, "object")]
        library = _Library(_row(LIB, 13, "endpoint", SymbolKind.Module, "object"))
        indexer = _Indexer(rows, {Q1: {Q1}})

        found = _definition(
            indexer, Q1, "    var e : endpoint;", "endpoint", library=library
        )

        assert found == [("ip.ivy", 13)]

    def test_jumps_where_hover_points_from_in_scope_statement_rows(self):
        indexer = _Indexer([_monitor(Q2, 3), _row(A1, 6, "send")], {Q1: {Q1, Q2}})

        assert _definition(indexer, Q1, "    call send(x);", "send") == [("a1.ivy", 6)]

    def test_lists_in_scope_statement_rows_when_their_declaration_is_walled(self):
        indexer = _Indexer([_monitor(Q2, 3), _row(B1, 6, "send")], {Q1: {Q1, Q2}})

        assert _definition(indexer, Q1, "    call send(x);", "send") == [("q2.ivy", 3)]

    def test_lists_the_semantic_nodes_in_the_file_scope_only(self):
        model = _model((B1, 4, "foo"), (Q2, 8, "foo"))
        indexer = _Indexer([], {Q1: {Q1, Q2}})

        assert _definition(indexer, Q1, "    call foo;", "foo", model=model) == [
            ("q2.ivy", 7)
        ]

    def test_lists_the_semantic_nodes_in_the_file_scope_before_the_library(self):
        library = _Library(_row(LIB, 13, "foo"))
        indexer = _Indexer([], {Q1: {Q1, Q2}})

        found = _definition(
            indexer,
            Q1,
            "    call foo;",
            "foo",
            model=_model((Q2, 8, "foo")),
            library=library,
        )

        assert found == [("q2.ivy", 7)]

    def test_lists_nothing_for_a_reserved_word(self):
        indexer = _Indexer([_type(C2, 2, "this")], {C1: {C1, C2}})

        found = _definition(
            indexer, C1, "    var x : this;", "this", model=_model((C2, 3, "this"))
        )

        assert found == []

    def test_lists_an_array_instances_set_member_in_the_file_scope(self):
        indexer = _Indexer([_array_instance(Q2, 3)], {Q1: {Q1, Q2}})

        assert _definition(indexer, Q1, SET_CALL, "set") == [("q2.ivy", 3)]

    def test_lists_no_row_of_an_unrelated_layer(self):
        indexer = _Indexer([_row(B1, 3, "x")], {C1: {C1}})

        assert _definition(indexer, C1, "    call x;", "x") == []

    def test_lists_a_related_row_outside_the_file_scope_last(self):
        indexer = _Indexer([_row(A1, 3, "x")], {Q1: {Q1}})

        assert _definition(indexer, Q1, "    call x;", "x") == [("a1.ivy", 3)]


class TestImplementationFromTheFileScopeFirst:
    def test_lists_the_monitors_in_the_file_scope(self):
        rows = [_monitor(Q2, 3), _monitor(A1, 5), _monitor(B1, 7), _row(Q1, 4, "send")]
        indexer = _Indexer(rows, {Q1: {Q1, Q2}})

        assert _implementation(indexer, Q1, "action send(x:t) = {}", "send") == [
            ("q2.ivy", 3)
        ]

    def test_lists_related_monitors_when_none_is_in_the_file_scope(self):
        indexer = _Indexer([_monitor(A1, 5), _monitor(B1, 7)], {Q1: {Q1}})

        assert _implementation(indexer, Q1, "action send(x:t) = {}", "send") == [
            ("a1.ivy", 5)
        ]

    def test_a_monitors_declaration_comes_from_the_file_scope_first(self):
        indexer = _Indexer([_row(A2, 5, "send"), _row(Q3, 7, "send")], {Q1: {Q1, A2}})

        assert _implementation(indexer, Q1, "after send(x:t) {", "send") == [
            ("a2.ivy", 5)
        ]

    def test_a_set_monitors_declaration_is_the_array_instances_member(self):
        instance = _array_instance(Q2, 3, _row(Q2, 3, "set"), _monitor(Q2, 7, "set"))
        indexer = _Indexer([instance], {Q1: {Q1, Q2}})

        assert _implementation(indexer, Q1, "after set(x:t) {", "set") == [
            ("q2.ivy", 3)
        ]
