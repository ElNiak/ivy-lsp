"""Tests for the AST-to-symbol converter."""

import ivy  # noqa: F401
import pytest
from lsprotocol.types import SymbolKind

from ivy_lsp.core.parsing.ast_to_symbols import ast_to_symbols
from ivy_lsp.core.parsing.parser_session import IvyParserWrapper
from ivy_lsp.core.parsing.symbols import IvySymbol

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _parse_and_convert(source: str, filename: str = "test.ivy"):
    """Parse source and convert AST to symbols."""
    wrapper = IvyParserWrapper()
    result = wrapper.parse(source, filename)
    assert result.success, f"Parse failed: {result.errors}"
    return ast_to_symbols(result.ast, filename, source)


def _find_symbol(symbols, name, kind=None):
    """Find a symbol by name (and optionally kind) in a flat or nested list."""
    for sym in symbols:
        if sym.name == name and (kind is None or sym.kind == kind):
            return sym
        # Also search children
        found = _find_symbol(sym.children, name, kind)
        if found is not None:
            return found
    return None


# ---------------------------------------------------------------------------
# Test: Simple type declaration
# ---------------------------------------------------------------------------


class TestSimpleType:
    """Type declarations produce SymbolKind.Class."""

    def test_simple_type_produces_class_symbol(self):
        source = "#lang ivy1.7\n\ntype cid\n"
        symbols = _parse_and_convert(source)
        sym = _find_symbol(symbols, "cid")
        assert sym is not None, "Expected symbol 'cid'"
        assert sym.kind == SymbolKind.Class

    def test_simple_type_range_is_zero_based(self):
        source = "#lang ivy1.7\n\ntype cid\n"
        symbols = _parse_and_convert(source)
        sym = _find_symbol(symbols, "cid")
        assert sym is not None
        # 'type cid' is on line 3 (1-based), so line_idx=2 (0-based)
        assert sym.range[0] == 2, f"Expected start line 2, got {sym.range[0]}"

    def test_multiple_types(self):
        source = "#lang ivy1.7\n\ntype cid\ntype pkt_num\n"
        symbols = _parse_and_convert(source)
        assert _find_symbol(symbols, "cid") is not None
        assert _find_symbol(symbols, "pkt_num") is not None


# ---------------------------------------------------------------------------
# Test: several names after one keyword
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("declaration", "keyword", "details"),
    [
        ("individual a, b : t", "individual", [None, ": t"]),
        ("individual a(X:t) : t, b : bool", "individual", ["(X:t) : t", ": bool"]),
        ("var a : t, b : bool", "var", [": t", ": bool"]),
        (
            "destructor a(X:t) : t, b(X:t) : bool",
            "destructor",
            ["(X:t) : t", "(X:t) : bool"],
        ),
        ("constructor a(X:t) : t, b : t", "constructor", [None, None]),
        ("derived a(X:t) = X, b(X:t) = X", "derived", [None, None]),
        ("instance a : unknown(t), b : unknown(t)", "instance", [None, None]),
    ],
)
def test_each_name_of_a_list_has_its_own_row(declaration, keyword, details):
    head = "#lang ivy1.7\ntype t\n"
    rows = _parse_and_convert(f"{head}{declaration}\n")[1:]
    assert [(row.name, row.decl_keyword, row.detail) for row in rows] == [
        ("a", keyword, details[0]),
        ("b", keyword, details[1]),
    ]
    assert rows[0].kind == rows[1].kind

    on_two_lines = declaration.replace(", b", ",\n    b")
    rows = _parse_and_convert(f"{head}{on_two_lines}\n")[1:]
    assert [(row.name, row.range[0]) for row in rows] == [("a", 2), ("b", 3)]


# ---------------------------------------------------------------------------
# Test: Enum type
# ---------------------------------------------------------------------------


class TestEnumType:
    """Enum types produce Class with detail mentioning variants."""

    def test_enum_type_is_class(self):
        source = "#lang ivy1.7\n\ntype sk = {a, b}\n"
        symbols = _parse_and_convert(source)
        sym = _find_symbol(symbols, "sk")
        assert sym is not None
        assert sym.kind == SymbolKind.Class

    def test_enum_type_detail_mentions_variants(self):
        source = "#lang ivy1.7\n\ntype sk = {a, b}\n"
        symbols = _parse_and_convert(source)
        sym = _find_symbol(symbols, "sk")
        assert sym is not None
        assert sym.detail is not None
        assert "a" in sym.detail
        assert "b" in sym.detail


# ---------------------------------------------------------------------------
# Test: Object declaration
# ---------------------------------------------------------------------------


class TestObjectDecl:
    """Object declarations produce SymbolKind.Module."""

    def test_object_is_module(self):
        source = """\
#lang ivy1.7

object bit = {
    type this
    individual zero:bit
}
"""
        symbols = _parse_and_convert(source)
        sym = _find_symbol(symbols, "bit", SymbolKind.Module)
        assert sym is not None, "Expected Module symbol 'bit'"

    def test_object_has_children(self):
        source = """\
#lang ivy1.7

object bit = {
    type this
    individual zero:bit
    individual one:bit
}
"""
        symbols = _parse_and_convert(source)
        bit_sym = _find_symbol(symbols, "bit", SymbolKind.Module)
        assert bit_sym is not None
        # Children should include 'this' type and constants 'zero', 'one'
        child_names = [c.name for c in bit_sym.children]
        assert "zero" in child_names, f"Expected 'zero' in children, got {child_names}"
        assert "one" in child_names, f"Expected 'one' in children, got {child_names}"


# ---------------------------------------------------------------------------
# Test: Action declaration
# ---------------------------------------------------------------------------


class TestActionDecl:
    """Action declarations produce SymbolKind.Method (stateful procedures)."""

    def test_action_is_method(self):
        source = """\
#lang ivy1.7

type cid

action send(src:cid, dst:cid) returns (result:cid) = {
    result := src
}
"""
        symbols = _parse_and_convert(source)
        sym = _find_symbol(symbols, "send")
        assert sym is not None
        assert sym.kind == SymbolKind.Method

    def test_action_detail_contains_params(self):
        source = """\
#lang ivy1.7

type cid

action send(src:cid, dst:cid) returns (result:cid) = {
    result := src
}
"""
        symbols = _parse_and_convert(source)
        sym = _find_symbol(symbols, "send")
        assert sym is not None
        assert sym.detail is not None
        assert "src" in sym.detail
        assert "dst" in sym.detail

    def test_action_detail_contains_returns(self):
        source = """\
#lang ivy1.7

type cid

action send(src:cid, dst:cid) returns (result:cid) = {
    result := src
}
"""
        symbols = _parse_and_convert(source)
        sym = _find_symbol(symbols, "send")
        assert sym is not None
        assert sym.detail is not None
        assert "result" in sym.detail


# ---------------------------------------------------------------------------
# Test: Relation (parses as ConstantDecl with bool sort and args)
# ---------------------------------------------------------------------------


class TestRelation:
    """Relations produce SymbolKind.Function (they have parameters)."""

    def test_relation_is_function(self):
        source = """\
#lang ivy1.7

type cid

relation connected(X:cid, Y:cid)
"""
        symbols = _parse_and_convert(source)
        sym = _find_symbol(symbols, "connected")
        assert sym is not None
        assert sym.kind == SymbolKind.Function


# ---------------------------------------------------------------------------
# Test: Function keyword (pure function, not action)
# ---------------------------------------------------------------------------


class TestFunctionKeyword:
    """function keyword produces pure Function, distinct from action Method."""

    def test_function_is_function_not_method(self):
        source = """\
#lang ivy1.7

type t
function f(X:t) : t
"""
        symbols = _parse_and_convert(source)
        # function keyword parses as ConstantDecl or DerivedDecl, not ActionDecl
        # It should be Variable (ConstantDecl) or Function (if has args), NOT Method
        sym = _find_symbol(symbols, "f")
        assert sym is not None
        assert (
            sym.kind != SymbolKind.Method
        ), f"Pure function should NOT be Method (that's for actions), got {sym.kind}"


# ---------------------------------------------------------------------------
# Test: Alias declaration
# ---------------------------------------------------------------------------


class TestAliasDecl:
    """Alias declarations produce SymbolKind.Variable."""

    def test_alias_is_variable(self):
        source = """\
#lang ivy1.7

type cid
alias aid = cid
"""
        symbols = _parse_and_convert(source)
        sym = _find_symbol(symbols, "aid")
        assert sym is not None
        assert sym.kind == SymbolKind.Variable


# ---------------------------------------------------------------------------
# Test: Isolate declaration
# ---------------------------------------------------------------------------


class TestIsolateDecl:
    """Isolate declarations produce SymbolKind.Namespace."""

    def test_isolate_is_namespace(self):
        source = """\
#lang ivy1.7

type node

object protocol = {
    action step(n:node)
}

isolate iso_protocol = protocol
"""
        symbols = _parse_and_convert(source)
        sym = _find_symbol(symbols, "iso_protocol")
        assert sym is not None
        assert sym.kind == SymbolKind.Namespace


# ---------------------------------------------------------------------------
# Test: Property and Axiom
# ---------------------------------------------------------------------------


class TestPropertyAxiom:
    """PropertyDecl and AxiomDecl produce SymbolKind.Property."""

    def test_axiom_is_property(self):
        source = """\
#lang ivy1.7

type t
relation r(X:t, Y:t)

axiom [symmetry] r(X,Y) -> r(Y,X)
"""
        symbols = _parse_and_convert(source)
        sym = _find_symbol(symbols, "symmetry")
        assert sym is not None
        assert sym.kind == SymbolKind.Property

    def test_property_decl_is_property(self):
        source = """\
#lang ivy1.7

type t
relation r(X:t, Y:t)

property [reflexivity] r(X,X)
"""
        symbols = _parse_and_convert(source)
        sym = _find_symbol(symbols, "reflexivity")
        assert sym is not None
        assert sym.kind == SymbolKind.Property


# ---------------------------------------------------------------------------
# Test: Nested objects (hierarchy reconstruction from flat list)
# ---------------------------------------------------------------------------


class TestNestedObjects:
    """Flat dot-prefixed names are reconstructed into parent/child hierarchy."""

    def test_nested_object_becomes_child(self):
        source = """\
#lang ivy1.7

object frame = {
    object ack = {
        type this
    }
    type this
}
"""
        symbols = _parse_and_convert(source)
        frame_sym = _find_symbol(symbols, "frame", SymbolKind.Module)
        assert frame_sym is not None
        # 'ack' should be a child of 'frame', not at top level
        ack_child = None
        for child in frame_sym.children:
            if child.name == "ack" and child.kind == SymbolKind.Module:
                ack_child = child
                break
        assert ack_child is not None, (
            f"Expected 'ack' as child of 'frame', "
            f"got children: {[c.name for c in frame_sym.children]}"
        )

    def test_nested_object_not_at_top_level(self):
        source = """\
#lang ivy1.7

object frame = {
    object ack = {
        type this
    }
    type this
}
"""
        symbols = _parse_and_convert(source)
        # Top-level should have 'frame' but NOT 'frame.ack' or standalone 'ack'
        top_names = [s.name for s in symbols]
        assert "frame.ack" not in top_names
        assert "frame" in top_names

    def test_deeply_nested_constants(self):
        source = """\
#lang ivy1.7

object frame = {
    object ack = {
        type this
        individual largest_acked:frame.ack
    }
    type this
}
"""
        symbols = _parse_and_convert(source)
        frame_sym = _find_symbol(symbols, "frame", SymbolKind.Module)
        assert frame_sym is not None
        ack_child = _find_symbol(frame_sym.children, "ack", SymbolKind.Module)
        assert ack_child is not None
        # 'largest_acked' should be nested under ack
        child_names = [c.name for c in ack_child.children]
        assert (
            "largest_acked" in child_names
        ), f"Expected 'largest_acked' in ack children, got {child_names}"

    def test_four_level_nesting(self):
        """Four levels of nested objects are correctly reconstructed."""
        source = """\
#lang ivy1.7

object a = {
    object b = {
        object c = {
            type this
        }
    }
}
"""
        symbols = _parse_and_convert(source)
        a_sym = _find_symbol(symbols, "a", SymbolKind.Module)
        assert a_sym is not None
        b_sym = _find_symbol(a_sym.children, "b", SymbolKind.Module)
        assert (
            b_sym is not None
        ), f"Expected 'b' as child of 'a', got: {[c.name for c in a_sym.children]}"
        c_sym = _find_symbol(b_sym.children, "c", SymbolKind.Module)
        assert (
            c_sym is not None
        ), f"Expected 'c' as child of 'b', got: {[c.name for c in b_sym.children]}"
        # 'type this' should be child of c
        this_sym = _find_symbol(c_sym.children, "this", SymbolKind.Class)
        assert (
            this_sym is not None or len(c_sym.children) >= 1
        ), f"Expected 'this' in c's children, got: {[c.name for c in c_sym.children]}"

    def test_duplicate_name_object_plus_type(self):
        """Object and inner 'type this' sharing name 'bit': type nests under object.

        The parser expands ``type this`` inside ``object bit`` to a TypeDecl
        named ``"bit"``, so both the ObjectDecl and the TypeDecl share the
        same name.  The Module (object) should win as the root symbol and
        the Class (type) should be nested as its child.
        """
        source = """\
#lang ivy1.7

object bit = {
    type this
    individual zero:bit
}
"""
        symbols = _parse_and_convert(source)
        # 'bit' Module should be at root
        bit_module = _find_symbol(symbols, "bit", SymbolKind.Module)
        assert bit_module is not None, "Expected Module 'bit' at root"
        # The type 'bit' (from 'type this') should be a Class child of the Module
        type_child = None
        for c in bit_module.children:
            if c.kind == SymbolKind.Class:
                type_child = c
                break
        assert type_child is not None, (
            f"Expected a Class child (from 'type this') under 'bit' Module, got: "
            f"{[(c.name, c.kind) for c in bit_module.children]}"
        )


# ---------------------------------------------------------------------------
# Test: File path propagation
# ---------------------------------------------------------------------------


class TestFilePathPropagation:
    """All symbols should carry the filename."""

    def test_all_symbols_have_file_path(self):
        source = """\
#lang ivy1.7

type cid
type pkt_num
alias aid = cid
"""
        symbols = _parse_and_convert(source, filename="myfile.ivy")
        for sym in symbols:
            assert (
                sym.file_path == "myfile.ivy"
            ), f"Symbol '{sym.name}' has file_path={sym.file_path!r}"

    def test_children_have_file_path(self):
        source = """\
#lang ivy1.7

object bit = {
    type this
    individual zero:bit
}
"""
        symbols = _parse_and_convert(source, filename="objects.ivy")
        bit_sym = _find_symbol(symbols, "bit", SymbolKind.Module)
        assert bit_sym is not None
        for child in bit_sym.children:
            assert (
                child.file_path == "objects.ivy"
            ), f"Child '{child.name}' has file_path={child.file_path!r}"


# ---------------------------------------------------------------------------
# Test: 0-based range values
# ---------------------------------------------------------------------------


class TestRangeValues:
    """All symbol ranges should be 0-based tuples."""

    def test_range_is_four_tuple(self):
        source = "#lang ivy1.7\n\ntype cid\n"
        symbols = _parse_and_convert(source)
        sym = _find_symbol(symbols, "cid")
        assert sym is not None
        assert len(sym.range) == 4

    def test_range_values_are_ints(self):
        source = "#lang ivy1.7\n\ntype cid\n"
        symbols = _parse_and_convert(source)
        sym = _find_symbol(symbols, "cid")
        assert sym is not None
        for val in sym.range:
            assert isinstance(val, int), f"Range value {val!r} is not int"


# ---------------------------------------------------------------------------
# Test: Module declaration
# ---------------------------------------------------------------------------


class TestModuleDecl:
    """Module declarations produce SymbolKind.Module."""

    def test_module_is_module(self):
        source = """\
#lang ivy1.7

module counter(t) = {
    individual val : t
    action up = {
        val := val + 1;
    }
}
"""
        symbols = _parse_and_convert(source)
        sym = _find_symbol(symbols, "counter")
        assert sym is not None
        assert sym.kind == SymbolKind.Module


# ---------------------------------------------------------------------------
# Test: Definition declaration
# ---------------------------------------------------------------------------


class TestDefinitionDecl:
    """Definition declarations produce SymbolKind.Function."""

    def test_definition_is_function(self):
        source = """\
#lang ivy1.7

type t
individual zero:t
definition zero = 0
"""
        symbols = _parse_and_convert(source)
        # DefinitionDecl defines with auto-generated label like 'def1'
        # Check we have at least a Function-kind symbol from the definition
        func_syms = [s for s in symbols if s.kind == SymbolKind.Function]
        found_def = any("def" in s.name for s in func_syms)
        assert found_def, (
            f"Expected a Function symbol from definition, "
            f"got: {[(s.name, s.kind) for s in symbols]}"
        )


# ---------------------------------------------------------------------------
# Test: Robustness — empty and error cases
# ---------------------------------------------------------------------------


class TestRobustness:
    """Converter handles edge cases gracefully."""

    def test_empty_decls(self):
        source = "#lang ivy1.7\n"
        symbols = _parse_and_convert(source)
        assert isinstance(symbols, list)

    def test_returns_list_of_ivy_symbols(self):
        source = "#lang ivy1.7\n\ntype cid\n"
        symbols = _parse_and_convert(source)
        for sym in symbols:
            assert isinstance(sym, IvySymbol)

    def test_mixin_declarations_produce_method(self):
        source = """\
#lang ivy1.7

type t

object foo = {
    action step(x:t)
}

before foo.step {
    require x ~= x;
}
"""
        symbols = _parse_and_convert(source)
        sym_names = [s.name for s in symbols]
        # Should have 't', 'foo', and the mixin target 'foo.step'
        assert "t" in sym_names
        assert "foo" in sym_names
        # Mixin should produce a Method symbol for the mixee (action monitor)
        mixin_sym = _find_symbol(symbols, "step", SymbolKind.Method)
        assert (
            mixin_sym is not None
        ), f"Expected mixin Method symbol, got: {[(s.name, s.kind) for s in symbols]}"


# ---------------------------------------------------------------------------
# Test: Instance declaration (expanded by parser into ObjectDecl)
# ---------------------------------------------------------------------------


class TestInstanceDecl:
    """Instance declarations are expanded by the parser."""

    def test_instance_produces_module(self):
        source = """\
#lang ivy1.7

type node

module counter(t) = {
    individual val : t
    action up = {
        val := val + 1;
    }
}

instance idx : counter(node)
"""
        symbols = _parse_and_convert(source)
        # Instance 'idx' is expanded to ObjectDecl by the parser
        sym = _find_symbol(symbols, "idx")
        assert sym is not None
        assert sym.kind == SymbolKind.Module


# ---------------------------------------------------------------------------
# Integration test: parse real quic_types.ivy
# ---------------------------------------------------------------------------


class TestQuicTypesIntegration:
    """Parse real quic_types.ivy and verify key symbols exist."""

    def test_find_cid_symbol(self, quic_types_source, quic_types_path):
        symbols = _parse_and_convert(quic_types_source, str(quic_types_path))
        sym = _find_symbol(symbols, "cid")
        assert sym is not None, "Expected 'cid' in quic_types.ivy symbols"
        assert sym.kind == SymbolKind.Class

    def test_find_pkt_num_symbol(self, quic_types_source, quic_types_path):
        symbols = _parse_and_convert(quic_types_source, str(quic_types_path))
        sym = _find_symbol(symbols, "pkt_num")
        assert sym is not None, "Expected 'pkt_num' in quic_types.ivy symbols"
        assert sym.kind == SymbolKind.Class

    def test_find_bit_object(self, quic_types_source, quic_types_path):
        symbols = _parse_and_convert(quic_types_source, str(quic_types_path))
        sym = _find_symbol(symbols, "bit", SymbolKind.Module)
        assert sym is not None, "Expected Module 'bit' in quic_types.ivy symbols"

    def test_find_stream_kind_enum(self, quic_types_source, quic_types_path):
        symbols = _parse_and_convert(quic_types_source, str(quic_types_path))
        sym = _find_symbol(symbols, "stream_kind")
        assert sym is not None, "Expected 'stream_kind' in quic_types.ivy symbols"
        assert sym.kind == SymbolKind.Class
        # Should have detail mentioning enum variants
        assert sym.detail is not None
        assert "unidir" in sym.detail
        assert "bidir" in sym.detail

    def test_multiple_symbols_present(self, quic_types_source, quic_types_path):
        symbols = _parse_and_convert(quic_types_source, str(quic_types_path))
        # quic_types has many types: cid, version, pkt_num, microsecs, etc.
        assert len(symbols) >= 5, f"Expected at least 5 symbols, got {len(symbols)}"

    def test_file_path_set_on_all(self, quic_types_source, quic_types_path):
        symbols = _parse_and_convert(quic_types_source, str(quic_types_path))

        def check_file_path(sym_list, path_str):
            for sym in sym_list:
                assert (
                    sym.file_path == path_str
                ), f"Symbol '{sym.name}' has file_path={sym.file_path!r}"
                check_file_path(sym.children, path_str)

        check_file_path(symbols, str(quic_types_path))


# ---------------------------------------------------------------------------
# Test: Export declaration name without prefix
# ---------------------------------------------------------------------------


class TestExportDecl:
    """Export declarations produce SymbolKind.Event with clean name."""

    def test_export_name_without_prefix(self):
        source = """\
#lang ivy1.7

type t

action send(x:t)

export send
"""
        symbols = _parse_and_convert(source)
        export_syms = [s for s in symbols if s.kind == SymbolKind.Event]
        assert len(export_syms) >= 1, (
            "Expected at least 1 Event symbol, got: "
            f"{[(s.name, s.kind) for s in symbols]}"
        )
        # Name should be 'send', not 'export send'
        assert (
            export_syms[0].name == "send"
        ), f"Expected name='send', got name='{export_syms[0].name}'"
        # Detail should carry the export prefix
        assert export_syms[0].detail is not None
        assert "export" in export_syms[0].detail


# ---------------------------------------------------------------------------
# Test: Alias has correct range (not matching comment)
# ---------------------------------------------------------------------------


class TestAliasRange:
    """Alias declarations should point to the actual declaration line."""

    def test_alias_has_correct_range(self):
        source = """\
#lang ivy1.7

type cid
# alias aid mentioned in a comment
alias aid = cid
"""
        symbols = _parse_and_convert(source)
        sym = _find_symbol(symbols, "aid")
        assert sym is not None
        # 'alias aid = cid' is on line 5 (1-based), so line_idx=4 (0-based)
        assert (
            sym.range[0] == 4
        ), f"Expected alias on line 4 (0-based), got {sym.range[0]}"


# ---------------------------------------------------------------------------
# Test: Module has non-zero range
# ---------------------------------------------------------------------------


class TestModuleRange:
    """Module declarations should have non-zero ranges."""

    def test_module_has_nonzero_range(self):
        source = """\
#lang ivy1.7

module counter(t) = {
    individual val : t
}
"""
        symbols = _parse_and_convert(source)
        sym = _find_symbol(symbols, "counter")
        assert sym is not None
        # Should not be all zeros
        assert sym.range != (
            0,
            0,
            0,
            0,
        ), f"Expected non-zero range for module, got {sym.range}"


# ---------------------------------------------------------------------------
# Test: Attribute declaration
# ---------------------------------------------------------------------------


class TestAttributeDecl:
    """Attribute declarations produce SymbolKind.Constant."""

    def test_attribute_produces_constant_symbol(self):
        source = "#lang ivy1.7\n\nattribute radix = 16\n"
        symbols = _parse_and_convert(source)
        sym = _find_symbol(symbols, "radix", SymbolKind.Constant)
        assert sym is not None, (
            "Expected Constant symbol 'radix', got: "
            f"{[(s.name, s.kind) for s in symbols]}"
        )
        assert sym.kind == SymbolKind.Constant

    def test_attribute_detail_contains_value(self):
        source = "#lang ivy1.7\n\nattribute radix = 16\n"
        symbols = _parse_and_convert(source)
        sym = _find_symbol(symbols, "radix", SymbolKind.Constant)
        assert sym is not None
        assert sym.detail is not None
        assert "attribute radix = 16" in sym.detail

    # An attribute whose value is ``this`` keeps Ivy's ``This`` node there, at the
    # top level and inside an object. The value is an ``Atom`` whose symbol is the
    # ``This``, and ``Atom.__repr__`` prints its symbol with ``str()``, so each
    # expected detail is the detail Ivy prints when ``This`` has no printer, with
    # the object address replaced by ``this``. Inside ``object o`` the attribute
    # is the root row ``o.foo``, beside the row ``o``.

    def test_attribute_value_this_reads_as_ivy_text(self):
        source = "#lang ivy1.7\n\nattribute foo = this\n"
        symbols = _parse_and_convert(source)
        sym = _find_symbol(symbols, "foo", SymbolKind.Constant)
        assert sym is not None
        assert sym.detail == "attribute foo = this"
        assert " object at 0x" not in sym.detail, sym.detail
        again = _find_symbol(_parse_and_convert(source), "foo", SymbolKind.Constant)
        assert again is not None
        assert again.detail == sym.detail, f"{again.detail!r} != {sym.detail!r}"

    def test_attribute_value_this_in_an_object_reads_as_ivy_text(self):
        source = "#lang ivy1.7\n\nobject o = {\n    attribute foo = this\n}\n"
        symbols = _parse_and_convert(source)
        sym = _find_symbol(symbols, "o.foo", SymbolKind.Constant)
        assert sym is not None
        assert sym.detail == "attribute o.foo = this"
        assert " object at 0x" not in sym.detail, sym.detail
        again = _find_symbol(_parse_and_convert(source), "o.foo", SymbolKind.Constant)
        assert again is not None
        assert again.detail == sym.detail, f"{again.detail!r} != {sym.detail!r}"

    def test_attribute_file_path(self):
        source = "#lang ivy1.7\n\nattribute radix = 16\n"
        symbols = _parse_and_convert(source, "my_file.ivy")
        sym = _find_symbol(symbols, "radix", SymbolKind.Constant)
        assert sym is not None
        assert sym.file_path == "my_file.ivy"

    def test_dotted_attribute_stays_at_root(self):
        """Dotted attribute names are callatom references, not nested scopes."""
        source = """\
#lang ivy1.7

type stream_pos
attribute stream_pos.cardinality = 4
"""
        symbols = _parse_and_convert(source)
        # The attribute should be at root level with its full dotted name,
        # NOT nested under the 'stream_pos' type.
        attr = None
        for s in symbols:
            if s.kind == SymbolKind.Constant and "stream_pos" in s.name:
                attr = s
                break
        assert attr is not None, (
            f"Expected Constant attribute with 'stream_pos' in name at root, "
            f"got: {[(s.name, s.kind) for s in symbols]}"
        )
        # Verify it was NOT nested under stream_pos type
        stream_type = _find_symbol(symbols, "stream_pos", SymbolKind.Class)
        if stream_type is not None:
            child_kinds = [c.kind for c in stream_type.children]
            assert (
                SymbolKind.Constant not in child_kinds
            ), "Dotted attribute should NOT be nested under the type"

    def test_deeply_dotted_attribute(self):
        """Deeply dotted attribute names stay at root level."""
        source = """\
#lang ivy1.7

object frame = {
    type this
}
attribute frame.rst_stream.handle.weight = "0.02"
"""
        symbols = _parse_and_convert(source)
        # The attribute should be at root, not nested under frame
        frame_sym = _find_symbol(symbols, "frame", SymbolKind.Module)
        assert frame_sym is not None
        # No Constant children should exist on frame
        const_children = [
            c for c in frame_sym.children if c.kind == SymbolKind.Constant
        ]
        assert len(const_children) == 0, (
            f"Deeply dotted attribute should NOT be nested under 'frame', "
            f"found: {[(c.name, c.kind) for c in const_children]}"
        )
        # Should be findable at root level
        root_constants = [s for s in symbols if s.kind == SymbolKind.Constant]
        assert len(root_constants) >= 1, "Expected at least one root-level Constant"


# ---------------------------------------------------------------------------
# Test: declarations merged in through ``include`` that carry no location
# ---------------------------------------------------------------------------
# An ``after``/``before`` mixin inside an ``object`` (or ``module``) in an
# included file becomes a synthetic ``ActionDecl`` (``o.a[afterN]``) with no
# ``lineno`` and ``defines()`` returning ``(name, None)``. The decl-level
# include check cannot see it is foreign, so it lands in the including file's
# outline at line 0. Measured on the real bgp workspace: 4054 of 5234 symbols
# were such phantoms. The statements inside that body keep their own
# ``lineno.filename``: the textual file under ``include``, the instantiation
# site under ``instance``.
# ---------------------------------------------------------------------------


_INCLUDED_OBJECT_MIXIN_LIB = (
    "#lang ivy1.7\n\n"
    "object o = {\n"
    "    type t\n"
    "    action a(x:t) = {\n"
    "        require x = x\n"
    "    }\n"
    "    after a {\n"
    "        ensure true\n"
    "    }\n"
    "}\n"
)

_INCLUDED_MODULE_MIXIN_LIB = (
    "#lang ivy1.7\n\n"
    "module m(t) = {\n"
    "    action a(x:t) = {\n"
    "        require x = x\n"
    "    }\n"
    "    after a {\n"
    "        ensure true\n"
    "    }\n"
    "}\n"
)

_MAIN_INCLUDING_LIB = (
    "#lang ivy1.7\n\n"
    "include lib\n\n"
    "export action main_act = {\n"
    "    require true\n"
    "}\n"
)

_MAIN_INSTANTIATING_LIB_MODULE = (
    "#lang ivy1.7\n\n"
    "include lib\n\n"
    "type u\n"
    "instance i : m(u)\n\n"
    "export action main_act = {\n"
    "    require true\n"
    "}\n"
)


def _flatten(symbols):
    out = []
    for sym in symbols:
        out.append(sym)
        out.extend(_flatten(sym.children))
    return out


def _mixin_symbols(symbols):
    return [s for s in _flatten(symbols) if "[after" in s.name or "[before" in s.name]


def _parse_with_lib(tmp_path, lib_source, main_source):
    lib_path = tmp_path / "lib.ivy"
    main_path = tmp_path / "main.ivy"
    lib_path.write_text(lib_source)
    main_path.write_text(main_source)

    def resolver(name, from_file):
        return str(lib_path) if name == "lib" else None

    wrapper = IvyParserWrapper(resolve_callback=resolver)
    result = wrapper.parse(main_source, str(main_path))
    assert result.success, f"Parse failed: {result.errors}"
    return ast_to_symbols(result.ast, str(main_path), main_source)


class TestIncludedMixinNotAttributedToIncludingFile:
    """A location-less declaration belongs to the file its body names."""

    def test_main_outline_excludes_included_object_mixin(self, tmp_path):
        symbols = _parse_with_lib(
            tmp_path, _INCLUDED_OBJECT_MIXIN_LIB, _MAIN_INCLUDING_LIB
        )
        names = [s.name for s in _flatten(symbols)]
        assert "main_act" in names
        assert _mixin_symbols(symbols) == [], (
            "the included object's mixin must not appear in main.ivy's outline, "
            f"got {names}"
        )
        assert not any(n == "o" or n.startswith("o.") for n in names), names

    def test_lib_parsed_standalone_keeps_its_mixin_symbol(self, tmp_path):
        """Proves the fix is attribution, not loss."""
        lib_path = tmp_path / "lib.ivy"
        lib_path.write_text(_INCLUDED_OBJECT_MIXIN_LIB)
        wrapper = IvyParserWrapper()
        result = wrapper.parse(_INCLUDED_OBJECT_MIXIN_LIB, str(lib_path))
        assert result.success, f"Parse failed: {result.errors}"
        symbols = ast_to_symbols(result.ast, str(lib_path), _INCLUDED_OBJECT_MIXIN_LIB)
        assert len(_mixin_symbols(symbols)) == 1, [s.name for s in _flatten(symbols)]

    def test_local_instance_of_included_module_keeps_its_mixin_symbol(self, tmp_path):
        """The instantiation site is local, so the synthetic mixin is local too.

        Guards against the over-correction of dropping every location-less
        declaration: on bgp 225 of 4069 are local instance expansions.
        """
        symbols = _parse_with_lib(
            tmp_path, _INCLUDED_MODULE_MIXIN_LIB, _MAIN_INSTANTIATING_LIB_MODULE
        )
        names = [s.name for s in _flatten(symbols)]
        assert "main_act" in names
        assert "i" in names
        assert len(_mixin_symbols(symbols)) == 1, names

    def test_local_instance_expansion_symbols_sit_on_the_instance_line(self, tmp_path):
        """An expansion has no location of its own; its body names the site.

        ``instance i : m(u)`` is line 5 (0-based) of the main fixture. Every
        symbol the expansion produces must land there rather than at the
        zero range the keyword scan falls back to.
        """
        symbols = _parse_with_lib(
            tmp_path, _INCLUDED_MODULE_MIXIN_LIB, _MAIN_INSTANTIATING_LIB_MODULE
        )
        flat = _flatten(symbols)
        assert _mixin_symbols(symbols)[0].range[0] == 5
        at_zero = [s.name for s in flat if s.range == (0, 0, 0, 0)]
        assert at_zero == [], at_zero


class _Loc:
    def __init__(self, filename, line=1):
        self.filename = filename
        self.line = line


class _Node:
    """Minimal stand-in for an Ivy AST node: ``args`` plus optional ``lineno``."""

    def __init__(self, args=(), filename=None, line=1):
        self.args = tuple(args)
        self.lineno = _Loc(filename, line) if filename else None

    def defines(self):
        return []


class TestDescendantRuleDefaults:
    """Pins the descendant rule's two default biases for shapes bgp never had.

    The rule runs only when the declaration and its direct arguments carry no
    location (a direct argument with one is decided by the older strategy 3),
    so every fixture here keeps the located nodes at least two levels down.
    """

    def test_no_located_descendant_is_treated_as_local(self):
        from ivy_lsp.core.parsing.ast_to_symbols import is_from_included_file

        decl = _Node(args=[_Node(args=[_Node()])])
        assert is_from_included_file(decl, "/abs/main.ivy") is False

    def test_any_local_descendant_keeps_the_declaration(self):
        from ivy_lsp.core.parsing.ast_to_symbols import is_from_included_file

        decl = _Node(
            args=[
                _Node(
                    args=[
                        _Node(filename="/abs/lib.ivy"),
                        _Node(args=[_Node(filename="/abs/main.ivy")]),
                    ]
                )
            ]
        )
        assert is_from_included_file(decl, "/abs/main.ivy") is False

    def test_only_foreign_descendants_marks_it_foreign(self):
        from ivy_lsp.core.parsing.ast_to_symbols import is_from_included_file

        decl = _Node(args=[_Node(args=[_Node(filename="/abs/lib.ivy")])])
        assert is_from_included_file(decl, "/abs/main.ivy") is True


class TestAnchorUnlocatedSymbols:
    """Pins the anchoring pass on shapes the bgp corpus never exercised."""

    _SOURCE = "#lang ivy1.7\n\ntype u\ninstance i : m(u)\n\naction z = {}\n"

    def _sym(self, name, rng=(0, 0, 0, 0)):
        return IvySymbol(name=name, kind=SymbolKind.Method, range=rng)

    def test_no_local_descendant_leaves_the_zero_range(self):
        from ivy_lsp.core.parsing.ast_to_symbols import _anchor_unlocated_symbols

        syms = [self._sym("i.a[after1]")]
        decl = _Node(args=[_Node(args=[_Node()])])
        _anchor_unlocated_symbols(syms, decl, "/abs/main.ivy", self._SOURCE)
        assert syms[0].range == (0, 0, 0, 0)

    def test_first_local_descendant_in_source_order_wins(self):
        from ivy_lsp.core.parsing.ast_to_symbols import _anchor_unlocated_symbols

        syms = [self._sym("i.a[after1]"), self._sym("kept", (5, 0, 5, 13))]
        decl = _Node(
            args=[
                _Node(args=[_Node(filename="/abs/lib.ivy", line=9)]),
                _Node(args=[_Node(filename="/abs/main.ivy", line=4)]),
                _Node(filename="/abs/main.ivy", line=6),
            ]
        )
        _anchor_unlocated_symbols(syms, decl, "/abs/main.ivy", self._SOURCE)
        assert syms[0].range == (3, 0, 3, len("instance i : m(u)"))
        assert syms[1].range == (5, 0, 5, 13), "a located symbol is never moved"
