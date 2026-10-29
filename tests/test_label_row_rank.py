"""One rule orders a label's rows (engine-landing 388, 379's R1, R2 and R9).

A statement row names a declaration made elsewhere (``import X``, ``export X``,
``implement X``, ``before X``, ``after X``, ``around X``); a declaration row declares
its own name (``export action`` and ``import action`` included). ``rank_label_rows``
puts first: with a cursor, a declaration row of the cursor's file on the cursor's
line; then a declaration row before a statement row; then the nearer row by
``rank_by_scope``'s score; then the first by file path, then by line.
``lookup_in_file_scope`` adds the cursor line's own declaration to a lookup that
reads only top-level rows whenever a top-level namesake exists.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

from lsprotocol.types import SymbolKind

from ivy_lsp.core.indexer.workspace_indexer import SymbolLocation
from ivy_lsp.core.parsing.symbols import DECL_KEYWORDS, STATEMENT_KEYWORDS, IvySymbol
from ivy_lsp.infra.utils.scope_ranking import (
    FileScope,
    label_row_ranker,
    rank_by_scope,
    rank_label_rows,
)
from ivy_lsp.infra.utils.symbol_resolver import lookup_in_file_scope

HERE = "/w/here.ivy"
NEAR = "/w/near.ivy"  # in scope, the same folder
FAR = "/v/far.ivy"  # in scope, another folder
OUT = "/u/out.ivy"  # out of scope, another folder
SCOPE = {HERE, NEAR, FAR}


def _row(path, line, keyword="action", name="x", children=None):
    """A row of *name* in *path* starting on *line*, written with *keyword*."""
    return IvySymbol(
        name=name,
        kind=SymbolKind.Method,
        range=(line, 0, line, 9),
        children=children or [],
        file_path=path,
        decl_keyword=keyword,
    )


def _places(rows):
    """Each row's (path, line, keyword), in order."""
    return [(r.file_path, r.range[0], r.decl_keyword) for r in rows]


class TestStatementKeywords:
    def test_the_six_statement_words(self):
        assert STATEMENT_KEYWORDS == {
            "import",
            "export",
            "implement",
            "before",
            "after",
            "around",
        }

    def test_every_statement_word_is_a_declaration_keyword(self):
        assert STATEMENT_KEYWORDS <= DECL_KEYWORDS


class TestDeclarationBeforeStatement:
    def test_a_declaration_row_comes_before_a_statement_row(self):
        rows = [_row(HERE, 3, "after"), _row(HERE, 9, "action")]

        ranked = rank_label_rows(rows, HERE, SCOPE)

        assert _places(ranked) == [(HERE, 9, "action"), (HERE, 3, "after")]

    def test_a_farther_declaration_beats_a_nearer_statement(self):
        rows = [_row(HERE, 1, "export"), _row(FAR, 5, "export action")]

        ranked = rank_label_rows(rows, HERE, SCOPE)

        assert _places(ranked) == [(FAR, 5, "export action"), (HERE, 1, "export")]

    def test_a_row_with_no_keyword_reads_as_a_declaration(self):
        rows = [_row(HERE, 1, "implement"), _row(FAR, 2, None)]

        ranked = rank_label_rows(rows, HERE, SCOPE)

        assert _places(ranked) == [(FAR, 2, None), (HERE, 1, "implement")]


class TestScopeThenPlace:
    def test_the_nearer_declaration_comes_first(self):
        rows = [_row(OUT, 1), _row(FAR, 1), _row(NEAR, 1), _row(HERE, 1)]

        ranked = rank_label_rows(rows, HERE, SCOPE)

        assert [r.file_path for r in ranked] == [HERE, NEAR, FAR, OUT]

    def test_equal_scores_order_by_path_then_line(self):
        # Three rows of one score, fed in neither path nor line order: a sort
        # that kept the input order among equal scores would leave them so.
        z, b7, b2 = "/v/z.ivy", "/v/b.ivy", "/v/b.ivy"
        rows = [_row(z, 1), _row(b7, 7), _row(b2, 2)]

        ranked = rank_label_rows(rows, HERE, {HERE, z, b7})

        assert [(r.file_path, r.range[0]) for r in ranked] == [
            ("/v/b.ivy", 2),
            ("/v/b.ivy", 7),
            ("/v/z.ivy", 1),
        ]


class TestTheCursorsLine:
    def test_the_declaration_on_the_cursors_line_comes_first(self):
        rows = [_row(HERE, 4), _row(HERE, 9), _row(HERE, 14)]

        ranked = rank_label_rows(rows, HERE, SCOPE, cursor=(HERE, 9))

        assert [r.range[0] for r in ranked] == [9, 4, 14]

    def test_without_a_cursor_the_first_line_comes_first(self):
        rows = [_row(HERE, 14), _row(HERE, 9), _row(HERE, 4)]

        ranked = rank_label_rows(rows, HERE, SCOPE)

        assert [r.range[0] for r in ranked] == [4, 9, 14]

    def test_a_statement_row_on_the_cursors_line_does_not_come_first(self):
        rows = [_row(HERE, 3, "after"), _row(FAR, 1)]

        ranked = rank_label_rows(rows, HERE, SCOPE, cursor=(HERE, 3))

        assert _places(ranked) == [(FAR, 1, "action"), (HERE, 3, "after")]

    def test_another_files_row_on_that_line_does_not_come_first(self):
        rows = [_row(NEAR, 5), _row(HERE, 2)]

        ranked = rank_label_rows(rows, HERE, SCOPE, cursor=(HERE, 5))

        assert [(r.file_path, r.range[0]) for r in ranked] == [(HERE, 2), (NEAR, 5)]


class TestRowShapes:
    def test_symbol_locations_rank_by_their_symbols(self):
        after, action = _row(HERE, 3, "after"), _row(FAR, 1)
        rows = [
            SymbolLocation(symbol=after, filepath=HERE, range=after.range),
            SymbolLocation(symbol=action, filepath=FAR, range=action.range),
        ]

        ranked = rank_label_rows(rows, HERE, SCOPE, cursor=(HERE, 3))

        assert [r.symbol for r in ranked] == [action, after]


class TestOneRankerPerRequest:
    """``label_row_ranker`` ranks a request's labels as ``rank_label_rows`` does."""

    def test_each_label_is_ranked_by_its_own_rows_files(self):
        # The first label meets FAR before HERE; the second, OUT before NEAR.
        first = [_row(FAR, 1), _row(HERE, 9)]
        second = [_row(OUT, 1), _row(NEAR, 4), _row(FAR, 2)]
        rank = label_row_ranker(HERE, SCOPE)

        ranked = [rank(first), rank(second)]

        assert ranked == [
            rank_label_rows(first, HERE, SCOPE),
            rank_label_rows(second, HERE, SCOPE),
        ]
        assert [[r.file_path for r in label] for label in ranked] == [
            [HERE, FAR],
            [NEAR, FAR, OUT],
        ]

    def test_a_cursor_holds_for_its_own_call_only(self):
        rows = [_row(HERE, 4), _row(HERE, 9)]
        rank = label_row_ranker(HERE, SCOPE)

        ranked = [rank(rows, cursor=(HERE, 9)), rank(rows)]

        assert [[r.range[0] for r in call] for call in ranked] == [[9, 4], [4, 9]]


class TestTheLayerPartitionStays:
    """``rank_by_scope``'s order and partition, kept by the rule without a scope."""

    ONE, TWO, THREE = "/q/one.ivy", "/q/two.ivy", "/q/three.ivy"

    def _resolver(self):
        return SimpleNamespace(
            _file_to_layer={HERE: "a", self.ONE: "a", self.THREE: "b"},
            _layer_by_id={
                "a": SimpleNamespace(depends_on=[]),
                "b": SimpleNamespace(depends_on=[]),
            },
        )

    def test_rank_by_scope_keeps_its_order(self):
        rows = [_row(self.THREE, 1), _row(self.TWO, 1), _row(self.ONE, 1)]
        rows.append(_row(HERE, 1))

        ranked = rank_by_scope(rows, HERE, set(), resolver=self._resolver())

        # The other layer's row goes while a visible one exists; the same
        # layer's row (4) precedes the unmapped one (5).
        assert [r.file_path for r in ranked] == [HERE, self.ONE, self.TWO]

    def test_the_rule_keeps_the_partition(self):
        rows = [_row(self.THREE, 1), _row(self.TWO, 1), _row(self.ONE, 1)]

        ranked = rank_label_rows(rows, HERE, set(), resolver=self._resolver())

        assert [r.file_path for r in ranked] == [self.ONE, self.TWO]


class TestLookupWithCursorLine:
    FILE_SCOPE = FileScope(HERE, SCOPE)

    def _indexer(self, found, rows):
        """An indexer whose lookup gives *found* and whose file HERE holds *rows*."""
        indexer = MagicMock(spec=["lookup_symbol", "get_symbols"])
        indexer.lookup_symbol.return_value = found
        indexer.get_symbols.side_effect = lambda path: rows if path == HERE else []
        return indexer

    def test_adds_a_nested_declaration_a_top_level_namesake_hides(self):
        top = _row(FAR, 2, name="handle")
        nested = _row(HERE, 9, name="handle")
        found = [SymbolLocation(symbol=top, filepath=FAR, range=top.range)]
        rows = [_row(HERE, 7, "object", name="err", children=[nested])]

        results = lookup_in_file_scope(
            self._indexer(found, rows), "handle", HERE, 9, self.FILE_SCOPE
        )

        assert [(r.symbol, r.filepath, r.range) for r in results] == [
            (top, FAR, top.range),
            (nested, HERE, nested.range),
        ]

    def test_adds_no_statement_row_and_no_other_line(self):
        rows = [
            _row(HERE, 9, "after", name="handle"),
            _row(HERE, 8, name="handle"),
            _row(HERE, 9, name="other"),
        ]

        results = lookup_in_file_scope(
            self._indexer([], rows), "handle", HERE, 9, self.FILE_SCOPE
        )

        assert results == []

    def test_adds_a_row_the_lookup_already_holds_once(self):
        nested = _row(HERE, 9, name="handle")
        found = [SymbolLocation(symbol=nested, filepath=HERE, range=nested.range)]

        results = lookup_in_file_scope(
            self._indexer(found, [nested]), "handle", HERE, 9, self.FILE_SCOPE
        )

        assert [r.symbol for r in results] == [nested]

    def test_an_indexer_without_file_rows_adds_none(self):
        top = _row(FAR, 2, name="handle")
        found = SymbolLocation(symbol=top, filepath=FAR, range=top.range)
        indexer = MagicMock(spec=["lookup_symbol"])
        indexer.lookup_symbol.return_value = [found]

        assert lookup_in_file_scope(indexer, "handle", HERE, 9, self.FILE_SCOPE) == [
            found
        ]
