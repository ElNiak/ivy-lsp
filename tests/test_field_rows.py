"""Struct-field rows, destructor sorts and variant rows (engine-landing 414).

A struct's fields are not declarations of Ivy's parse: they are the atoms of the
``TypeDecl``'s ``StructSort``. Each gives one row named as Ivy names the field
(``obj_s.sa`` inside ``object obj_s``; a top-level ``type rec = struct {a, b}``
names its fields ``a`` and ``b``, beside ``rec``; a named struct inside an object
names its field in the object, ``on.x``), of kind ``Field``, keyword ``field`` (the
field's line holds no keyword), detail ``: <sort>`` and on the field's own line; a
module copy's field rows sit on its ``instance`` line. A destructor's row records
its sort (``(X:obj_d) : t``) and keeps keyword ``destructor``. The row the
``TypeDecl`` before a ``variant V of B`` gives ``V`` takes keyword ``variant`` and
detail ``of B``; no row is added for the variant. ``parser_shape_parts`` reads such
a detail's base sort, and a variant's type row still makes its ``TypeNode``; a field
row makes no model node. Both fields travel through ``to_dict`` and ``from_dict``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import ivy.ivy_ast  # noqa: F401
import pytest
from lsprotocol.types import SymbolKind

from ivy_lsp.core.parsing.ast_to_symbols import ast_to_symbols
from ivy_lsp.core.parsing.parser_session import IvyParserWrapper
from ivy_lsp.core.parsing.symbol_to_model import KEYWORD_KINDS, parser_shape_parts
from ivy_lsp.core.parsing.symbols import IvySymbol, iter_qualified_rows
from ivy_lsp.core.semantic.nodes import SymbolNode, TypeNode
from ivy_lsp.infra.config import reset_config
from tests.helpers.call_edges import build_live, build_stored

pytestmark = pytest.mark.unit

# The premise's fixture, and an object holding a named struct.
MAIN = """#lang ivy1.7

type t
type u
type base

type rec = struct {
    a : t,
    b : u
}

object obj_s = {
    type this = struct {
        sa : t,
        sb : rec
    }
}

object obj_v = {
    variant this of base = struct {
        va : t
    }
}

object obj_d = {
    type this
    destructor dval(X:obj_d) : t
}

module m(d) = {
    type this = struct {
        ma : d
    }
    object inner = {
        variant this of base = struct {
            ia : d
        }
    }
}

instance mc : m(t)

action use(p:rec, q:obj_s, r:obj_v) = {
    var x := p.a;
    var y := q.sb.b
}

object on = {
    type rec2 = struct {
        x : t
    }
}
"""

FILENAME = "m.ivy"


def _line(text: str) -> int:
    """The 0-based line of MAIN whose stripped text is *text*; it is the only one."""
    (line,) = [i for i, row in enumerate(MAIN.splitlines()) if row.strip() == text]
    return line


# Every field row: (qualified name, its line's stripped text, detail). A module
# copy's two fields sit on the ``instance`` line, with the copy's sort.
FIELDS: Tuple[Tuple[str, str, str], ...] = (
    ("a", "a : t,", ": t"),
    ("b", "b : u", ": u"),
    ("obj_s.sa", "sa : t,", ": t"),
    ("obj_s.sb", "sb : rec", ": rec"),
    ("obj_v.va", "va : t", ": t"),
    ("on.x", "x : t", ": t"),
    ("mc.ma", "instance mc : m(t)", ": t"),
    ("mc.inner.ia", "instance mc : m(t)", ": t"),
)
FIELD_NAMES = frozenset(name for name, _, _ in FIELDS)


@pytest.fixture(autouse=True)
def _fresh_config():
    reset_config()
    yield
    reset_config()


def _write_main(root: Path) -> str:
    path = root / FILENAME
    path.write_text(MAIN)
    return str(path)


@pytest.fixture
def rows(tmp_path) -> List[IvySymbol]:
    """MAIN's rows on the parser path."""
    path = _write_main(tmp_path)
    parse = IvyParserWrapper().parse(MAIN, filename=path)
    assert parse.success, parse.errors
    return ast_to_symbols(parse.ast, path, MAIN)


def _named(rows: List[IvySymbol], qualified: str) -> List[IvySymbol]:
    return [row for name, row in iter_qualified_rows(rows) if name == qualified]


def _by_keyword(rows: List[IvySymbol], keyword: str) -> Dict[str, List[IvySymbol]]:
    found: Dict[str, List[IvySymbol]] = {}
    for name, row in iter_qualified_rows(rows):
        if row.decl_keyword == keyword:
            found.setdefault(name, []).append(row)
    return found


class TestFieldRows:
    @pytest.mark.parametrize(
        "qualified, text, detail", FIELDS, ids=[name for name, _, _ in FIELDS]
    )
    def test_a_struct_field_has_one_field_row_on_its_own_line(
        self, rows, qualified, text, detail
    ):
        found = _named(rows, qualified)
        assert len(found) == 1, (qualified, found)
        (row,) = found
        assert (row.kind, row.decl_keyword, row.detail) == (
            SymbolKind.Field,
            "field",
            detail,
        )
        assert row.range[0] == row.range[2] == _line(text)

    def test_the_field_rows_are_the_structs_fields_and_no_others(self, rows):
        fields = _by_keyword(rows, "field")
        assert set(fields) == FIELD_NAMES
        assert all(len(found) == 1 for found in fields.values()), fields

    def test_no_field_row_doubles_a_part_of_its_name(self, rows):
        names = {name for name, _ in iter_qualified_rows(rows)}
        assert "obj_s.sa" in names
        assert not names & {"obj_s.obj_s.sa", "obj_s.obj_s.sb", "obj_v.obj_v.va"}
        assert not names & {"mc.mc.ma", "mc.inner.inner.ia", "on.rec2.x"}


class TestADestructorRow:
    def test_it_records_its_sort_and_keeps_its_keyword(self, rows):
        (row,) = _named(rows, "obj_d.dval")
        assert (row.decl_keyword, row.detail) == ("destructor", "(X:obj_d) : t")


# Every type's row: (keyword, detail). The two variants' rows read by the
# qualified names their ``type this`` rows have today.
TYPE_ROWS = {
    "t": ("type", None),
    "u": ("type", None),
    "base": ("type", None),
    "rec": ("type", None),
    "obj_s.obj_s": ("type", None),
    "obj_v.obj_v": ("variant", "of base"),
    "obj_d.obj_d": ("type", None),
    "mc.mc": ("type", None),
    "mc.inner.inner": ("variant", "of base"),
    "on.rec2": ("type", None),
}


class TestAVariantsTypeRow:
    def test_only_a_variants_type_row_takes_keyword_variant_and_its_base(self, rows):
        types = {
            name: (row.decl_keyword, row.detail)
            for name, row in iter_qualified_rows(rows)
            if row.kind == SymbolKind.Class
        }
        assert types == TYPE_ROWS

    def test_the_variant_adds_no_row(self, rows):
        variants = _by_keyword(rows, "variant")
        assert {name: len(found) for name, found in variants.items()} == {
            "obj_v.obj_v": 1,
            "mc.inner.inner": 1,
        }
        # Nor a row of another keyword under the variant's name.
        assert (
            len(_named(rows, "obj_v.obj_v")) == len(_named(rows, "mc.inner.inner")) == 1
        )

    def test_its_row_reads_its_base_sort_through_the_one_reader(self, rows):
        (row,) = _named(rows, "obj_v.obj_v")
        kind = KEYWORD_KINDS[row.decl_keyword]
        assert kind == "type"
        assert parser_shape_parts(kind, row.detail, "tier1").base_sort == "base"


class TestTheReader:
    def test_a_variant_detail_reads_its_base_sort(self):
        parts = parser_shape_parts("type", "of tls.extension", "tier1")
        assert parts.base_sort == "tls.extension"
        assert (parts.is_enum, parts.variants, parts.sort) == (False, (), None)

    def test_an_enum_detail_reads_as_before_with_no_base_sort(self):
        parts = parser_shape_parts("type", "enum: red, blue", "tier1")
        assert (parts.is_enum, parts.variants, parts.base_sort) == (
            True,
            ("red", "blue"),
            None,
        )

    @pytest.mark.parametrize("detail", [None, "", "   "])
    def test_a_plain_type_has_no_base_sort(self, detail):
        assert parser_shape_parts("type", detail, "tier1").base_sort is None

    def test_field_makes_no_node_kind_and_variant_makes_a_type(self):
        assert "field" not in KEYWORD_KINDS
        assert KEYWORD_KINDS.get("variant") == "type"


def _nodes(model) -> List[tuple]:
    """Every node of a one-file model, by what it states, sorted."""
    nodes = [*model.get_nodes_by_type(TypeNode), *model.get_nodes_by_type(SymbolNode)]
    return sorted(
        (
            type(node).__name__,
            node.qualified_name,
            node.line,
            getattr(node, "kind", None),
            getattr(node, "sort_name", None),
            getattr(node, "is_enum", None),
            tuple(getattr(node, "variants", ()) or ()),
        )
        for node in nodes
    )


class TestTheModel:
    """A field row makes no node; a variant's type row makes its one ``TypeNode``."""

    def test_no_node_has_a_field_rows_name_on_either_build(self, tmp_path, rows):
        # The control reads the rows this landing adds. (``rows`` wrote MAIN to
        # tmp_path, the one file both builds read.)
        assert set(_by_keyword(rows, "field")) == FIELD_NAMES
        root = str(tmp_path)
        stored, live = build_stored(root, {}), build_live(root, {})
        assert _nodes(stored) == _nodes(live)
        for model in (stored, live):
            names = {node[1] for node in _nodes(model)}
            # Control: this build read MAIN (its declarations are nodes), so the
            # absence below is of field nodes, not of the file.
            assert {"rec", "obj_s.obj_s", "use"} <= names, sorted(names)
            assert not names & FIELD_NAMES

    @pytest.mark.parametrize("qualified", ["obj_v.obj_v", "mc.inner.inner"])
    def test_a_variants_type_row_gives_one_type_node(self, tmp_path, rows, qualified):
        (row,) = _named(rows, qualified)
        assert row.decl_keyword == "variant"
        root = str(tmp_path)
        for model in (build_stored(root, {}), build_live(root, {})):
            found = [node for node in _nodes(model) if node[1] == qualified]
            assert [(n[0], n[5], n[6]) for n in found] == [("TypeNode", False, ())]


class TestTheRoundTrip:
    @pytest.mark.parametrize(
        "qualified, keyword, detail",
        [
            ("obj_s.sa", "field", ": t"),
            ("mc.inner.ia", "field", ": t"),
            ("obj_v.obj_v", "variant", "of base"),
            ("obj_d.dval", "destructor", "(X:obj_d) : t"),
        ],
    )
    def test_to_dict_and_from_dict_keep_the_keyword_and_detail(
        self, rows, qualified, keyword, detail
    ):
        found = _named(rows, qualified)
        assert [(r.decl_keyword, r.detail) for r in found] == [(keyword, detail)]
        back = IvySymbol.from_dict(json.loads(json.dumps(found[0].to_dict())))
        assert (back.decl_keyword, back.detail, back.kind) == (
            keyword,
            detail,
            found[0].kind,
        )
