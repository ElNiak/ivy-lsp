"""A sort's variants are read from the rows (engine-landing 414).

The method calls' table of each sort's variants (``variant V of B`` gives
``B → V``) is read from a file's ``variant`` rows by
``reference_extraction.variants_from_rows``, on both builds and on every tier: the
type row Ivy's parser gives a variant, and below Tier 1 the row the lexer scan gives
``variant this of B``, named by its object's last name part and nested under the
object, as Tier 1's is. It replaces 412's two readers, the text's ``variant`` lines
(the stored build, and a live build below Tier 1) and the parse's ``VariantDecl``s (a
live build at Tier 1): on their fixtures it gives the table they gave, each base's
variants in the order they are written. A module copy's variant, which neither of
them read, is read at Tier 1; a module's own body gives none below it. A
``type this = struct`` gives no variant, and the lexer scan gives a struct's fields
no row.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import ivy.ivy_ast  # noqa: F401
import pytest
from lsprotocol.types import SymbolKind

from ivy_lsp.core.parsing import reference_extraction
from ivy_lsp.core.parsing.fallback_scanner import fallback_scan
from ivy_lsp.core.parsing.symbols import IvySymbol, iter_qualified_rows
from ivy_lsp.core.parsing.tiered_extractor import TieredExtractor
from tests.helpers.navigation_texts import METHODS, VARIANT_COPY

pytestmark = pytest.mark.unit

# Two variants of ``frame`` in objects written before and after ``other``'s, the
# second in ``frame`` reopened (``...``), as ``minip_stack/ping_frame.ivy`` reopens
# it: Ivy's parser's rows nest ``frame.ping`` under the first ``frame``, before
# ``other``.
ORDER = """#lang ivy1.7

type t

object frame = {
    type this
    object ack = {
        variant this of frame = struct {
            a : t
        }
    }
}

object other = {
    variant this of frame = struct {
        b : t
    }
}

object frame = {
    ...
    object ping = {
        variant this of frame = struct {
            c : t
        }
    }
}
"""

# A struct type in an object beside a variant's.
STRUCTS = """#lang ivy1.7

type t

object base = {
    type this
}

object s = {
    type this = struct {
        x : t
    }
}

object v = {
    variant this of base = struct {
        y : t
    }
}
"""

# The lexer scan's reading of a variant: ``variant this`` in a nested object, one with
# a dotted base, a named variant, and one outside every scope.
LEXER = """#lang ivy1.7

type t

object frame = {
    type this
    object ack = {
        variant this of frame = struct {
            n : t
        }
    }
}

object ext = {
    variant this of tls.extension = struct {
        m : t
    }
}

variant named of frame = struct {
    k : t
}

variant this of t = struct {
    j : t
}
"""

# How a table is read: the live build's rows at a tier, or the stored build's (Tier
# 1's rows through ``to_dict``/``from_dict``).
READINGS = [
    pytest.param(1, False, id="live tier 1"),
    pytest.param(1, True, id="stored tier 1"),
    pytest.param(2, False, id="live tier 2"),
]


def _rows(tmp_path, source: str, tier: int, stored: bool = False) -> List[IvySymbol]:
    """The rows a live extraction at *tier* gives *source*, or their stored copy."""
    path = tmp_path / "variants.ivy"
    path.write_text(source)
    extractor = TieredExtractor(
        resolve_callback=lambda _name, _from_file: None, skip_tier1=tier != 1
    )
    result = extractor.extract(source, str(path), force_tier=tier)
    assert result.tier_used == tier, result.errors
    if stored:
        return [IvySymbol.from_dict(row.to_dict()) for row in result.symbols]
    return result.symbols


def _table(
    tmp_path, source: str, tier: int, stored: bool = False
) -> Dict[str, List[str]]:
    """The variants table the row builder reads from *source*'s rows."""
    rows = _rows(tmp_path, source, tier, stored)
    return reference_extraction.variants_from_rows(source, rows, tier)


def _variant_rows(rows: List[IvySymbol]) -> List[Tuple[str, IvySymbol]]:
    """Every ``variant`` row with its qualified name, in the rows' own order."""
    return [
        (q, row)
        for q, row in iter_qualified_rows(rows)
        if row.decl_keyword == "variant"
    ]


def _line(source: str, text: str) -> int:
    """The 0-based line of *source* whose stripped text is *text*."""
    (index,) = [i for i, line in enumerate(source.splitlines()) if line.strip() == text]
    return index


class TestTheOldReadersTablesOnTheirFixtures:
    """The row builder gives the table 412's readers gave on their tests' fixtures."""

    @pytest.mark.parametrize("tier, stored", READINGS)
    def test_a_variant_in_a_nested_object_is_its_bases(self, tmp_path, tier, stored):
        # METHODS: `variant this of frame` inside `object ack` inside `object frame`
        # (412's `TestMethodCalls` and `TestTheLiveBuildBelowTierOneReadsVariants`).
        assert _table(tmp_path, METHODS, tier, stored) == {"frame": ["frame.ack"]}

    @pytest.mark.parametrize("stored", [False, True], ids=["live", "stored"])
    def test_a_module_copys_variant_is_read_at_tier_one(self, tmp_path, stored):
        # VARIANT_COPY: `instance copy_ep : ep`, `ep` holding `variant this of base`;
        # neither of 412's readers read it (D19).
        assert _table(tmp_path, VARIANT_COPY, 1, stored) == {"base": ["copy_ep"]}

    def test_a_modules_own_variant_is_read_at_no_tier_below_one(self, tmp_path):
        # Ivy compiles a module's body only as its copies, which a lexer-tier
        # `instance` row does not hold.
        rows = _rows(tmp_path, VARIANT_COPY, 2)
        # The control: the lexer scan gives the module's variant its row.
        assert [q for q, _ in _variant_rows(rows)] == ["ep.ep"]
        assert reference_extraction.variants_from_rows(VARIANT_COPY, rows, 2) == {}


class TestTheWrittenOrder:
    """Each base's variants come in the order they are written, on every reading."""

    def test_the_parsers_rows_nest_a_later_variant_before_an_earlier_one(
        self, tmp_path
    ):
        """The control: the rows' own order is not the written order at Tier 1."""
        rows = _rows(tmp_path, ORDER, 1)
        assert [q for q, _ in _variant_rows(rows)] == [
            "frame.ack.ack",
            "frame.ping.ping",
            "other.other",
        ]

    @pytest.mark.parametrize("tier, stored", READINGS)
    def test_a_bases_variants_are_in_written_order(self, tmp_path, tier, stored):
        assert _table(tmp_path, ORDER, tier, stored) == {
            "frame": ["frame.ack", "other", "frame.ping"]
        }


class TestAStructIsNoVariant:
    """A ``type this = struct`` gives no entry; a ``variant this`` beside it does."""

    @pytest.mark.parametrize("tier, stored", READINGS)
    def test_only_the_variant_gives_an_entry(self, tmp_path, tier, stored):
        rows = _rows(tmp_path, STRUCTS, tier, stored)
        # The control: the struct's object has its own type row (its field's row,
        # Tier 1's, is no type row).
        assert [
            (q, row.decl_keyword)
            for q, row in iter_qualified_rows(rows)
            if q.startswith("s.") and row.kind == SymbolKind.Class
        ] == [("s.s" if tier == 1 else "s.this", "type")]
        assert reference_extraction.variants_from_rows(STRUCTS, rows, tier) == {
            "base": ["v"]
        }


class TestTheLexerScansVariantRow:
    """``fallback_scan`` gives a variant the row Ivy's parser gives its type."""

    def _rows(self) -> Dict[str, List[IvySymbol]]:
        rows, error = fallback_scan(LEXER, "lexer.ivy")
        assert error is None
        found: Dict[str, List[IvySymbol]] = {}
        for qualified, row in iter_qualified_rows(rows):
            found.setdefault(qualified, []).append(row)
        return found

    @pytest.mark.parametrize(
        "qualified, detail, text",
        [
            pytest.param(
                "frame.ack.ack",
                "of frame",
                "variant this of frame = struct {",
                id="in a nested object",
            ),
            pytest.param(
                "ext.ext",
                "of tls.extension",
                "variant this of tls.extension = struct {",
                id="a dotted base",
            ),
            pytest.param(
                "named", "of frame", "variant named of frame = struct {", id="named"
            ),
        ],
    )
    def test_a_variant_has_one_row_named_and_nested_as_tier_ones(
        self, qualified, detail, text
    ):
        line = _line(LEXER, text)
        width = len(LEXER.splitlines()[line])
        assert [
            (row.kind, row.decl_keyword, row.detail, row.range)
            for row in self._rows().get(qualified, [])
        ] == [(SymbolKind.Class, "variant", detail, (line, 0, line, width))]

    def test_these_are_the_only_variant_rows(self):
        # `variant this` outside every scope names no sort: it has no row.
        assert sorted(
            q
            for q, rows in self._rows().items()
            if any(row.decl_keyword == "variant" for row in rows)
        ) == ["ext.ext", "frame.ack.ack", "named"]

    def test_a_struct_field_has_no_row_and_type_this_keeps_its_row(self):
        found = self._rows()
        assert [row.decl_keyword for row in found["frame.this"]] == ["type"]
        assert {q.rsplit(".", 1)[-1] for q in found} & {"n", "m", "k", "j"} == set()
