"""The file scope, related layers, the wall, jump lists and the scoped lookup (392).

A layer is related to a file's when it is the file's own, one it depends on, or one
that depends on it, ``depends_on`` read transitively both ways (389's R10); with no
layer maps, or for a file in no layer, every layer is (as ``get_layer_scope`` reads
no layer there). With a ``FileScope``, ``rank_label_rows`` drops a row outside the
file scope in an unrelated layer, and never a row inside it (R1, R9); without one
it keeps ``rank_by_scope``'s partition, as completion does (392's Q1).
"""

from __future__ import annotations

import threading
from types import SimpleNamespace

from lsprotocol.types import SymbolKind

from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer
from ivy_lsp.core.parsing.symbols import IvySymbol, SymbolTable
from ivy_lsp.infra.utils.scope_ranking import (
    FileScope,
    jump_list,
    rank_label_rows,
    related_layers,
)
from ivy_lsp.infra.utils.symbol_resolver import lookup_in_file_scope

Q1, Q2 = "/w/quic/q1.ivy", "/w/quic/q2.ivy"
A1, T1 = "/w/apt/a1.ivy", "/w/apt_tests/t1.ivy"
C1, M1 = "/w/coap/c1.ivy", "/w/minip/m1.ivy"
N1 = "/w/none/n1.ivy"  # in no layer


def _resolver():
    """Layer maps: apt is built on quic, apt_tests on apt; coap and minip on nothing."""
    depends = {
        "quic": [],
        "apt": ["quic"],
        "apt_tests": ["apt"],
        "coap": [],
        "minip": [],
    }
    return SimpleNamespace(
        _file_to_layer={
            Q1: "quic",
            Q2: "quic",
            A1: "apt",
            T1: "apt_tests",
            C1: "coap",
            M1: "minip",
        },
        _layer_by_id={
            lid: SimpleNamespace(id=lid, depends_on=deps)
            for lid, deps in depends.items()
        },
    )


def _row(path, line, name="x", keyword="action", children=()):
    return IvySymbol(
        name=name,
        kind=SymbolKind.Method,
        range=(line, 0, line, 9),
        children=list(children),
        file_path=path,
        decl_keyword=keyword,
    )


def _paths(rows):
    return [getattr(r, "filepath", None) or r.file_path for r in rows]


class _Indexer:
    """An indexer over real rows, with the workspace indexer's own lookups."""

    lookup_symbol = WorkspaceIndexer.lookup_symbol
    get_symbols = WorkspaceIndexer.get_symbols

    def __init__(self, *rows):
        self._symbol_table = SymbolTable()
        for row in rows:
            self._symbol_table.add_symbol(row)
        self._cache: dict = {}
        self._table_lock = threading.Lock()


class TestRelatedLayers:
    def test_from_a_protocol_the_layers_built_on_it_are_related(self):
        assert related_layers(_resolver(), Q1) == {"quic", "apt", "apt_tests"}

    def test_from_a_top_layer_the_layers_it_is_built_on_are_related(self):
        assert related_layers(_resolver(), T1) == {"apt_tests", "apt", "quic"}

    def test_from_a_layer_on_nothing_with_nothing_on_it_no_other_is(self):
        assert related_layers(_resolver(), C1) == {"coap"}

    def test_with_no_layer_maps_every_layer_is_related(self):
        assert related_layers(None, Q1) is None

    def test_from_a_file_in_no_layer_every_layer_is_related(self):
        assert related_layers(_resolver(), N1) is None


class TestFileScope:
    def test_the_file_itself_is_in_its_scope(self):
        assert FileScope(Q1, set()).contains(Q1)

    def test_a_relative_path_is_read_from_the_workspace_root(self):
        assert FileScope(Q1, {Q2}, workspace_root="/w").contains("quic/q2.ivy")

    def test_a_file_outside_the_scope_is_not_in_it(self):
        assert not FileScope(Q1, {Q2}).contains(A1)

    def test_a_row_in_no_layer_is_related(self):
        assert FileScope(C1, set(), _resolver()).related(N1)

    def test_an_unrelated_layers_row_is_not_related(self):
        assert not FileScope(C1, set(), _resolver()).related(A1)

    def test_with_no_layer_maps_every_row_is_related(self):
        assert FileScope(C1, set()).related(A1)


class TestTheWall:
    def test_a_row_in_the_file_scope_stays_whatever_its_layer(self):
        # 389's F10: a shared module's file scope crosses layers.
        scope = FileScope(C1, {A1}, _resolver())
        rows = [_row(A1, 3)]

        ranked = rank_label_rows(
            rows, C1, scope.scope_files, scope.resolver, scope=scope
        )

        assert ranked == rows

    def test_an_unrelated_row_outside_the_file_scope_goes_even_alone(self):
        scope = FileScope(C1, set(), _resolver())

        ranked = rank_label_rows(
            [_row(A1, 3)], C1, scope.scope_files, scope.resolver, scope=scope
        )

        assert ranked == []

    def test_a_row_of_a_layer_built_on_the_files_stays(self):
        scope = FileScope(Q1, set(), _resolver())
        rows = [_row(A1, 3)]

        ranked = rank_label_rows(
            rows, Q1, scope.scope_files, scope.resolver, scope=scope
        )

        assert ranked == rows

    def test_without_a_scope_a_lone_cross_layer_row_stays(self):
        rows = [_row(A1, 3)]

        assert rank_label_rows(rows, C1, set(), _resolver()) == rows


class TestJumpList:
    SCOPE = FileScope(Q1, {Q2}, _resolver())

    def test_a_first_row_in_the_file_scope_lists_the_rows_in_it(self):
        ranked = [_row(Q2, 3), _row(A1, 4)]

        assert jump_list(ranked, self.SCOPE) == ranked[:1]

    def test_statement_rows_in_it_give_way_to_the_declarations_they_name(self):
        ranked = [_row(A1, 4), _row(Q2, 3, keyword="after")]

        assert jump_list(ranked, self.SCOPE) == ranked[:1]

    def test_no_row_in_the_file_scope_lists_none(self):
        assert jump_list([_row(A1, 4)], self.SCOPE) == []


class TestLookupInFileScope:
    def test_adds_an_in_scope_nested_row_a_top_level_namesake_hides(self):
        # 389's F2: apt's own packet.ping_packet lost to minip's ping_packet.
        nested = _row(A1, 5, "ping_packet")
        indexer = _Indexer(
            _row(A1, 4, "packet", "object", [nested]), _row(M1, 13, "ping_packet")
        )

        rows = lookup_in_file_scope(indexer, "ping_packet", A1, 9, FileScope(A1, set()))

        assert sorted(_paths(rows)) == [A1, M1]

    def test_adds_no_nested_row_outside_the_file_scope(self):
        nested = _row(A1, 5, "ping_packet")
        indexer = _Indexer(
            _row(A1, 4, "packet", "object", [nested]), _row(M1, 13, "ping_packet")
        )

        rows = lookup_in_file_scope(indexer, "ping_packet", C1, 9, FileScope(C1, set()))

        assert _paths(rows) == [M1]

    def test_a_dotted_word_answers_with_the_first_suffix_in_the_file_scope(self):
        indexer = _Indexer(_row(Q2, 3, "frame"))

        rows = lookup_in_file_scope(indexer, "pkt.frame", Q1, 9, FileScope(Q1, {Q2}))

        assert _paths(rows) == [Q2]

    def test_a_dotted_word_whose_suffixes_find_rows_only_outside_keeps_its_own(self):
        indexer = _Indexer(_row(A1, 3, "frame"))

        rows = lookup_in_file_scope(indexer, "pkt.frame", Q1, 9, FileScope(Q1, set()))

        assert rows == []

    def test_a_reserved_word_takes_no_row(self):
        indexer = _Indexer(_row(Q2, 2, "this", "type"))

        assert lookup_in_file_scope(indexer, "this", Q1, 9, FileScope(Q1, {Q2})) == []

    def test_a_reserved_words_declaration_on_the_cursor_line_is_kept(self):
        indexer = _Indexer(_row(Q1, 9, "this", "type"))

        rows = lookup_in_file_scope(indexer, "this", Q1, 9, FileScope(Q1, set()))

        assert _paths(rows) == [Q1]
