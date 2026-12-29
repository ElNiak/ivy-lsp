"""Tests for SymbolReference extraction from Ivy source.

Both extractors make a candidate ``call`` reference for every name a body applies
or names that Ivy may compile as a call: a ``call`` statement's callee and an
inline call such as an assignment's right side (``x := f(y)``). A name Ivy
renames (a parameter, a return, a local), a label, a string, native code, a
``while`` condition and a ``call`` inside a comment make none. A call in an
action's body is that action's: its ``source_name`` is the action's qualified name
and its ``source_line`` the line of the action's row. A call in a monitor
(``before``, ``after`` or ``around X``) or in ``implement X`` is a call by X, with
no ``source_line``. The target is the name Ivy resolves from where the call is
written.
"""

from __future__ import annotations

import os

import ivy.ivy_ast  # noqa: F401
import pytest
from lsprotocol.types import SymbolKind

from ivy_lsp.core.parsing.reference_extraction import extract_references_regex
from ivy_lsp.core.parsing.symbols import IvySymbol, SymbolReference
from tests.helpers.module_copies import MODULE_USES, extracted_files

PATH = "/x/refs.ivy"


class TestSymbolReference:
    @pytest.mark.unit
    def test_create_call_reference(self):
        ref = SymbolReference(
            source_name="process",
            target_name="connect",
            kind="call",
            line=7,
        )
        assert ref.source_name == "process"
        assert ref.target_name == "connect"
        assert ref.kind == "call"
        assert ref.line == 7
        assert ref.col == 0
        assert ref.file_path is None
        assert ref.source_line is None


class TestEdgeTypes:
    @pytest.mark.unit
    def test_calls_edge_type_exists(self):
        from ivy_lsp.core.semantic.edges import SemanticEdgeType

        assert SemanticEdgeType.CALLS.value == "calls"


def _make_regex_only_extractor():
    """Create a TieredExtractor forced to use Tier 3 (regex only)."""
    from ivy_lsp.core.parsing.tiered_extractor import TieredExtractor

    ext = TieredExtractor()
    ext._parser_available = False
    ext._lexer_available = False
    return ext


def _make_lexer_only_extractor():
    """Create a TieredExtractor forced to use Tier 2 (lexer only)."""
    from ivy_lsp.core.parsing.tiered_extractor import TieredExtractor

    ext = TieredExtractor()
    ext._parser_available = False
    return ext


def _line(text: str, prefix: str, nth: int = 0) -> int:
    """The 0-based line of the *nth* line that, unindented, starts with *prefix*."""
    lines = [
        i for i, line in enumerate(text.split("\n")) if line.lstrip().startswith(prefix)
    ]
    return lines[nth]


def _rows(refs):
    """Each reference as (source, source line, target, call line), in one order."""
    assert all(r.kind == "call" for r in refs)
    return sorted(
        ((r.source_name, r.source_line, r.target_name, r.line) for r in refs),
        key=repr,
    )


class TestTier3RegexExtraction:
    @pytest.mark.unit
    def test_extracts_call_references(self):
        source = (
            "#lang ivy1.7\n"
            "type cid\n"
            "action connect(src:cid, dst:cid)\n"
            "action process(c:cid) = {\n"
            "    call connect(c, c);\n"
            "}\n"
        )
        ext = _make_regex_only_extractor()
        result = ext.extract(source, "test.ivy")
        assert result.tier_used == 3
        assert _rows(result.references) == [("process", 3, "connect", 4)]

    @pytest.mark.unit
    def test_extraction_result_has_references_field(self):
        from ivy_lsp.core.parsing.tiered_extractor import ExtractionResult

        result = ExtractionResult()
        assert result.references == []

    @pytest.mark.unit
    @pytest.mark.parametrize("fixture", ["implementation", "specification"])
    def test_a_section_block_is_no_body(self, fixture):
        """A bodiless action before a section block does not take its ``{``.

        Tier 3 has no row for the ``implement`` or monitor inside, so a call
        there has no owner at all, never the bodiless action.
        """
        source, _ = FIXTURES[f"{fixture}_section"]
        result = _make_regex_only_extractor().extract(source, PATH)
        assert result.tier_used == 3
        assert result.references == []

    @pytest.mark.unit
    def test_flat_object_members_are_found_by_position(self):
        """Tier 3 rows are flat: an object's members are the rows in its body.

        A member of a nested object is not a member of the outer one.
        """
        source = (
            "#lang ivy1.7\n"
            "type cid\n"
            "object outer = {\n"
            "    object inner = {\n"
            "        action log(c:cid)\n"
            "    }\n"
            "    action log_o(c:cid)\n"
            "    action go(c:cid) = {\n"
            "        call log(c);\n"
            "        call log_o(c);\n"
            "        call inner.log(c)\n"
            "    }\n"
            "}\n"
        )
        result = _make_regex_only_extractor().extract(source, PATH)
        assert result.tier_used == 3
        assert all(not row.children for row in result.symbols)
        assert _rows(result.references) == [
            ("go", 7, "log", 8),
            ("go", 7, "outer.inner.log", 10),
            ("go", 7, "outer.log_o", 9),
        ]


# ---------------------------------------------------------------------------
# Test: AST-based reference extraction helpers (no ivy dependency)
# ---------------------------------------------------------------------------


class TestGetLineNumber:
    """Tests for _get_line_number helper."""

    @pytest.mark.unit
    def test_none_returns_zero(self):
        from ivy_lsp.core.parsing.ast_to_symbols import _get_line_number

        assert _get_line_number(None) == 0

    @pytest.mark.unit
    def test_int_converts_1_based_to_0_based(self):
        from ivy_lsp.core.parsing.ast_to_symbols import _get_line_number

        assert _get_line_number(5) == 4
        assert _get_line_number(1) == 0

    @pytest.mark.unit
    def test_int_zero_clamps_to_zero(self):
        from ivy_lsp.core.parsing.ast_to_symbols import _get_line_number

        assert _get_line_number(0) == 0

    @pytest.mark.unit
    def test_object_with_line_attribute(self):
        from ivy_lsp.core.parsing.ast_to_symbols import _get_line_number

        class FakeLineno:
            line = 10

        assert _get_line_number(FakeLineno()) == 9

    @pytest.mark.unit
    def test_object_without_line_attribute(self):
        from ivy_lsp.core.parsing.ast_to_symbols import _get_line_number

        class FakeLineno:
            pass

        assert _get_line_number(FakeLineno()) == 0


class TestExtractReferencesFromAstGuards:
    """Tests for extract_references_from_ast edge cases."""

    @pytest.mark.unit
    def test_none_returns_empty(self):
        from ivy_lsp.core.parsing.ast_to_symbols import extract_references_from_ast

        assert extract_references_from_ast(None, "test.ivy", "") == []

    @pytest.mark.unit
    def test_no_decls_returns_empty(self):
        from ivy_lsp.core.parsing.ast_to_symbols import extract_references_from_ast

        class FakeAst:
            pass

        assert extract_references_from_ast(FakeAst(), "test.ivy", "") == []

    @pytest.mark.unit
    def test_empty_decls_returns_empty(self):
        from ivy_lsp.core.parsing.ast_to_symbols import extract_references_from_ast

        class FakeAst:
            decls = []

        assert extract_references_from_ast(FakeAst(), "test.ivy", "") == []


# ---------------------------------------------------------------------------
# Test: Tier 1 AST extraction via TieredExtractor (requires ivy)
# ---------------------------------------------------------------------------


class TestTier1AstExtraction:
    """Integration tests for AST-based reference extraction (Tier 1)."""

    def _extract(self, source: str, filepath: str = "test.ivy"):
        from ivy_lsp.core.parsing.tiered_extractor import TieredExtractor

        ext = TieredExtractor()
        return ext.extract(source, filepath)

    @pytest.mark.unit
    def test_ast_extracts_call_references(self):
        source = (
            "#lang ivy1.7\n"
            "type cid\n"
            "action connect(src:cid, dst:cid)\n"
            "action process(c:cid) = {\n"
            "    call connect(c, c);\n"
            "}\n"
        )
        result = self._extract(source)
        assert result.tier_used == 1
        assert _rows(result.references) == [("process", 3, "connect", 4)]

    @pytest.mark.unit
    def test_ast_instance_body_names_are_candidates(self):
        source = (
            "#lang ivy1.7\n"
            "type node\n"
            "module counter(t) = {\n"
            "    individual val : t\n"
            "    action up = {\n"
            "        val := val + 1;\n"
            "    }\n"
            "}\n"
            "instance idx : counter(node)\n"
        )
        result = self._extract(source)
        assert result.tier_used == 1
        # Whether an instance's body gives edges is Engine Landing 398's question.
        assert sorted({r.target_name for r in result.references}) == ["idx.val"]

    @pytest.mark.unit
    def test_ast_references_have_file_path(self):
        source = (
            "#lang ivy1.7\n"
            "type cid\n"
            "action connect(src:cid, dst:cid)\n"
            "action process(c:cid) = {\n"
            "    call connect(c, c);\n"
            "}\n"
        )
        result = self._extract(source, filepath="myfile.ivy")
        assert result.tier_used == 1
        assert result.references
        for ref in result.references:
            assert ref.file_path == "myfile.ivy"

    @pytest.mark.unit
    def test_ast_no_references_from_empty_source(self):
        source = "#lang ivy1.7\n"
        result = self._extract(source)
        assert result.tier_used == 1
        assert result.references == []

    @pytest.mark.unit
    def test_ast_generated_name_no_mixin_pairs_makes_no_reference(self):
        # The parser emits the monitor as an action named connect[after1] and a
        # MixinDecl tying it to connect. Without that MixinDecl the generated
        # name is never a call's source.
        from types import SimpleNamespace

        import ivy.ivy_ast as ia

        from ivy_lsp.core.parsing.ast_to_symbols import extract_references_from_ast
        from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

        source = (
            "#lang ivy1.7\n"
            "type cid\n"
            "action log(c:cid)\n"
            "action connect(c:cid)\n"
            "after connect {\n"
            "    call log(c)\n"
            "}\n"
        )
        parse = IvyParserWrapper().parse(source, filename="mon.ivy")
        assert parse.success
        unpaired = [d for d in parse.ast.decls if not isinstance(d, ia.MixinDecl)]
        assert len(unpaired) < len(parse.ast.decls)

        paired_refs = extract_references_from_ast(parse.ast, "mon.ivy", source)
        unpaired_refs = extract_references_from_ast(
            SimpleNamespace(decls=unpaired), "mon.ivy", source
        )

        assert _rows(paired_refs) == [("connect", None, "log", 5)]
        assert unpaired_refs == []


class TestTier2LexerExtraction:
    @pytest.mark.unit
    def test_lexer_extracts_call_references(self):
        source = (
            "#lang ivy1.7\n"
            "type cid\n"
            "action connect(src:cid, dst:cid)\n"
            "action process(c:cid) = {\n"
            "    call connect(c, c);\n"
            "}\n"
        )
        ext = _make_lexer_only_extractor()
        result = ext.extract(source, "test.ivy")
        assert result.tier_used == 2
        assert _rows(result.references) == [("process", 3, "connect", 4)]

    @pytest.mark.unit
    def test_a_monitor_in_an_object_drops_its_actions_parameters(self):
        """``before handle`` in ``o`` takes ``o.handle``'s parameters.

        The written name resolves from where the monitor is, so the parameter
        ``pkt`` is no candidate though a top-level action shares its name.
        """
        source = (
            "#lang ivy1.7\n"
            "type cid\n"
            "action pkt\n"
            "object o = {\n"
            "    action handle(pkt:cid) = {}\n"
            "    before handle {\n"
            "        call pkt\n"
            "    }\n"
            "}\n"
        )
        result = _make_lexer_only_extractor().extract(source, PATH)
        assert result.tier_used == 2
        assert all(r.target_name != "pkt" for r in result.references)

    @pytest.mark.unit
    def test_flat_isolate_members_are_found_by_position(self):
        """The lexer nests an object's members but leaves an isolate's flat."""
        result = _make_lexer_only_extractor().extract(ISOLATE, PATH)
        assert result.tier_used == 2
        (iso,) = [row for row in result.symbols if row.name == "iso"]
        assert iso.children == []
        assert _rows(result.references) == [
            ("run", _line(ISOLATE, "action run"), "iso.log", _line(ISOLATE, "call")),
            ("top", _line(ISOLATE, "action top"), "log", _line(ISOLATE, "call", 1)),
        ]

    @pytest.mark.unit
    def test_a_monitor_row_is_no_member_of_its_object(self):
        """``before foo`` inside ``o`` does not make ``call foo`` mean ``o.foo``."""
        result = _make_lexer_only_extractor().extract(MONITOR_IN_OBJECT, PATH)
        assert result.tier_used == 2
        (o,) = [row for row in result.symbols if row.name == "o"]
        assert "foo" in {child.name for child in o.children}
        assert _rows(result.references) == MONITOR_IN_OBJECT_REFS

    @pytest.mark.unit
    def test_this_is_the_innermost_object(self):
        """``this`` names the enclosing object; with none, it stands as written.

        Ivy's own parser fails on ``call this.bar``, so only the lexer's rows
        can show it.
        """
        source = (
            "#lang ivy1.7\n"
            "type cid\n"
            "object o = {\n"
            "    action bar(c:cid)\n"
            "    action go(c:cid) = {\n"
            "        call this.bar(c)\n"
            "    }\n"
            "}\n"
            "action top(c:cid) = {\n"
            "    call this.bar(c)\n"
            "}\n"
        )
        result = _make_lexer_only_extractor().extract(source, PATH)
        assert result.tier_used == 2
        assert _rows(result.references) == [
            ("o.go", 4, "o.bar", 5),
            ("top", 8, "this.bar", 9),
        ]


# ---------------------------------------------------------------------------
# Test: extract_references_regex() standalone function
# ---------------------------------------------------------------------------


def _make_action_symbol(
    name: str, start_line: int, detail: str | None = None
) -> IvySymbol:
    """Helper to build a minimal action row for tests.

    *detail* is the parameter list a parsed row carries (``(c:cid)``); the regex
    extractor reads a body's parameters from it.
    """
    return IvySymbol(
        name=name,
        kind=SymbolKind.Method,
        range=(start_line, 0, start_line, 0),
        detail=detail,
        decl_keyword="action",
    )


def _make_monitor_symbol(
    name: str, start_line: int, detail: str, keyword: str | None
) -> IvySymbol:
    """Helper to build a monitor's own row, named by the action it monitors."""
    return IvySymbol(
        name=name,
        kind=SymbolKind.Method,
        range=(start_line, 0, start_line, 0),
        detail=detail,
        decl_keyword=keyword,
    )


class TestExtractReferencesRegex:
    """Tests for extract_references_regex standalone function."""

    @pytest.mark.unit
    def test_candidates_of_an_action_body_and_a_monitor_body(self):
        source = (
            "type cid\n"  # line 0
            "action connect(src:cid, dst:cid)\n"  # line 1
            "action process(c:cid) = {\n"  # line 2
            "    call connect(c, c);\n"  # line 3
            "}\n"  # line 4
            "module endpoint = {\n"  # line 5
            "}\n"  # line 6
            "instance net : endpoint\n"  # line 7
            "before connect {\n"  # line 8
            "    call log(src);\n"  # line 9
            "}\n"  # line 10
        )
        syms = [
            _make_action_symbol("connect", 1, "(src:cid, dst:cid)"),
            _make_action_symbol("process", 2, "(c:cid)"),
            _make_monitor_symbol("connect", 8, "before connect", "before"),
        ]
        refs = extract_references_regex(source, "test.ivy", syms)
        assert _rows(refs) == [
            ("connect", None, "log", 9),
            ("process", 2, "connect", 3),
        ]

    @pytest.mark.unit
    def test_empty_source_returns_empty(self):
        refs = extract_references_regex("", "test.ivy", [])
        assert refs == []

    @pytest.mark.unit
    def test_no_references_in_plain_declarations(self):
        source = "type cid\naction connect(src:cid, dst:cid)\n"
        syms = [_make_action_symbol("connect", 1)]
        refs = extract_references_regex(source, "test.ivy", syms)
        assert refs == []

    @pytest.mark.unit
    def test_file_path_propagated(self):
        source = "action process(c:cid) = {\n    call connect(c, c);\n}\n"
        syms = [_make_action_symbol("process", 0, "(c:cid)")]
        refs = extract_references_regex(source, "/my/file.ivy", syms)
        assert refs
        assert all(r.file_path == "/my/file.ivy" for r in refs)

    @pytest.mark.unit
    def test_call_without_enclosing_action_skipped(self):
        source = "call connect(c, c);\n"
        # No action symbols to enclose the call
        refs = extract_references_regex(source, "test.ivy", [])
        assert refs == []

    @pytest.mark.unit
    def test_around_monitor(self):
        """An ``around`` has two rows on one line and one body."""
        source = (
            "action send(x:nat)\n"
            "around send {\n"
            "    call log(x);\n"
            "    ...\n"
            "    call log(x)\n"
            "}\n"
        )
        syms = [
            _make_action_symbol("send", 0, "(x:nat)"),
            _make_monitor_symbol("send", 1, "before send", "around"),
            _make_monitor_symbol("send", 1, "after send", "around"),
        ]
        refs = extract_references_regex(source, "test.ivy", syms)
        assert _rows(refs) == [("send", None, "log", 2), ("send", None, "log", 4)]

    @pytest.mark.unit
    def test_after_init_without_a_keyword(self):
        """A row with no keyword is read by its detail's first two words."""
        source = "after init {\n    call reset\n}\n"
        syms = [_make_monitor_symbol("init", 0, "after init {", None)]
        refs = extract_references_regex(source, "test.ivy", syms)
        assert _rows(refs) == [("init", None, "reset", 1)]

    @pytest.mark.unit
    def test_dotted_call_target(self):
        source = "action process(c:cid) = {\n    call conn.send(c);\n}\n"
        syms = [_make_action_symbol("process", 0, "(c:cid)")]
        refs = extract_references_regex(source, "test.ivy", syms)
        assert _rows(refs) == [("process", 0, "conn.send", 1)]

    @pytest.mark.unit
    def test_a_body_opens_before_the_next_row(self):
        """A bodiless action does not take the next declaration's ``{``."""
        source = "action handle(c:cid)\nbefore handle {\n    call log(c)\n}\n"
        syms = [
            _make_action_symbol("handle", 0, "(c:cid)"),
            _make_monitor_symbol("handle", 1, "before handle", "before"),
        ]
        refs = extract_references_regex(source, "test.ivy", syms)
        assert _rows(refs) == [("handle", None, "log", 2)]

    @pytest.mark.unit
    def test_the_innermost_body_owns_a_call(self):
        """Of two bodies that hold a call, the smaller one owns it.

        Once section blocks are skipped, no Ivy text nests one owner's body in
        another's, so these rows are built by hand.
        """
        source = (
            "action outer(c:cid) = {\n"
            "    before inner {\n"
            "        call log(c)\n"
            "    }\n"
            "}\n"
        )
        syms = [
            _make_action_symbol("outer", 0, "(c:cid)"),
            _make_monitor_symbol("inner", 1, "before inner", "before"),
        ]
        refs = extract_references_regex(source, "test.ivy", syms)
        inside = [row for row in _rows(refs) if row[3] == 2]
        assert ("inner", None, "log", 2) in inside
        assert all(source_name == "inner" for source_name, *_ in inside)

    @pytest.mark.unit
    def test_implement_with_parameters(self):
        """The lexer's detail is the line: the action ends at its ``(``."""
        source = "implement net.recv(s:sock) {\n    call handle\n}\n"
        syms = [
            _make_monitor_symbol(
                "net.recv", 0, "implement net.recv(s:sock) {", "implement"
            )
        ]
        refs = extract_references_regex(source, "test.ivy", syms)
        assert _rows(refs) == [("net.recv", None, "handle", 1)]

    @pytest.mark.unit
    def test_a_brace_in_a_comment_opens_no_body(self):
        """The object's body opens at its own ``{``, not at the comment's."""
        source = (
            "object o = # {\n"
            "{\n"
            "    action log(c:cid)\n"
            "    action go(c:cid) = {\n"
            "        call log(c)\n"
            "    }\n"
            "}\n"
        )
        syms = [
            IvySymbol(
                name="o",
                kind=SymbolKind.Module,
                range=(0, 0, 0, 0),
                children=[
                    _make_action_symbol("log", 2, "(c:cid)"),
                    _make_action_symbol("go", 3, "(c:cid)"),
                ],
                decl_keyword="object",
            )
        ]
        refs = extract_references_regex(source, "test.ivy", syms)
        assert _rows(refs) == [("o.go", 3, "o.log", 4)]

    @pytest.mark.unit
    @pytest.mark.parametrize("symbol", ['"}"', '"{"', '"#"', '"<<<"'])
    def test_a_quoted_symbol_hides_no_call(self, symbol):
        """A mark inside quotes ends no body and starts no comment or native code."""
        source = (
            "action go(c:cid) = {\n"
            f"    m := {symbol}; call log(c);\n"
            "    call bar(c)\n"
            "}\n"
            "action stop(c:cid) = {\n"
            "    call log(c)\n"
            "}\n"
        )
        syms = [
            _make_action_symbol("go", 0, "(c:cid)"),
            _make_action_symbol("stop", 4, "(c:cid)"),
        ]
        refs = extract_references_regex(source, "test.ivy", syms)
        calls = [row for row in _rows(refs) if row[2] != "m"]
        assert calls == [
            ("go", 0, "bar", 2),
            ("go", 0, "log", 1),
            ("stop", 4, "log", 5),
        ]

    @pytest.mark.unit
    def test_a_name_inside_quotes_makes_no_reference(self):
        source = 'action go(c:cid) = {\n    call log("call bar # quux")\n}\n'
        syms = [_make_action_symbol("go", 0, "(c:cid)")]
        refs = extract_references_regex(source, "test.ivy", syms)
        assert _rows(refs) == [("go", 0, "log", 1)]


# ---------------------------------------------------------------------------
# Test: both extractors on the same text (requires ivy)
# ---------------------------------------------------------------------------

OBJECTS = """#lang ivy1.7

type cid

action foo(c:cid)

object frame = {
    action log(c:cid)
    object ping = {
        action log(c:cid)
        action handle(c:cid) = {
            call log(c)
        }
    }
    object ack = {
        action log(c:cid)
        action audit(c:cid)
        action foo(c:cid)
        action handle(c:cid) = {
            call log(c)
        }
        around handle {
            call audit(c);
            ...
            call audit(c)
        }
    }
}

before frame.ack.handle {
    call foo(c)
}
"""

OBJECTS_REFS = sorted(
    [
        (
            "frame.ping.handle",
            _line(OBJECTS, "action handle"),
            "frame.ping.log",
            _line(OBJECTS, "call log"),
        ),
        (
            "frame.ack.handle",
            _line(OBJECTS, "action handle", 1),
            "frame.ack.log",
            _line(OBJECTS, "call log", 1),
        ),
        ("frame.ack.handle", None, "frame.ack.audit", _line(OBJECTS, "call audit")),
        (
            "frame.ack.handle",
            None,
            "frame.ack.audit",
            _line(OBJECTS, "call audit", 1),
        ),
        # A top-level monitor's call resolves from top level: `foo`, never
        # `frame.ack.foo`.
        ("frame.ack.handle", None, "foo", _line(OBJECTS, "call foo")),
    ],
    key=repr,
)

MISC = """#lang ivy1.7

type cid

action log_a(c:cid)
action log_b(c:cid)
action reset
action getv(c:cid) returns (r:cid) = {
    r := c
}

action first(c:cid) = {
    # a stray } in a comment, and a commented-out call:
    # call log_b(c)
    call log_a(c)
}

object holder = {
    <<< impl
        void unbalanced() {
    >>>
    action log_c(c:cid)
    action native_body(c:cid) = {
        <<<
            if (1) { // call log_c(c)
        >>>
    }
    action inner(c:cid) = {
        call log_c(c)
    }
}

action log_c(c:cid)

action outer(c:cid) = {
    call log_c(c)
}

action rec(c:cid) = {
    call rec(c)
}

action user(c:cid) = {
    var x := getv(c);
    call log_a(x)
}

action ext_send(c:cid)
implement ext_send {
    call log_b(c)
}

after init {
    call reset
}
"""

MISC_REFS = sorted(
    [
        (
            "first",
            _line(MISC, "action first"),
            "log_a",
            _line(MISC, "call log_a(c)"),
        ),
        (
            "holder.inner",
            _line(MISC, "action inner"),
            "holder.log_c",
            _line(MISC, "call log_c"),
        ),
        ("outer", _line(MISC, "action outer"), "log_c", _line(MISC, "call log_c", 1)),
        ("rec", _line(MISC, "action rec"), "rec", _line(MISC, "call rec")),
        ("user", _line(MISC, "action user"), "getv", _line(MISC, "var x := getv(c)")),
        ("user", _line(MISC, "action user"), "log_a", _line(MISC, "call log_a(x)")),
        ("ext_send", None, "log_b", _line(MISC, "call log_b")),
        # Nothing holds `init`; the reference says so all the same.
        ("init", None, "reset", _line(MISC, "call reset")),
    ],
    key=repr,
)

ISOLATE = """#lang ivy1.7

type cid

action log(c:cid)

isolate iso = {
    action log(c:cid)
    action run(c:cid) = {
        call log(c)
    }
}

action top(c:cid) = {
    call log(c)
}
"""

ISOLATE_REFS = sorted(
    [
        ("iso.run", _line(ISOLATE, "action run"), "iso.log", _line(ISOLATE, "call")),
        ("top", _line(ISOLATE, "action top"), "log", _line(ISOLATE, "call", 1)),
    ],
    key=repr,
)

MONITOR_IN_OBJECT = """#lang ivy1.7

type cid

action foo(c:cid)

object o = {
    action bar(c:cid)
    before foo {
        call foo(c);
        call bar(c)
    }
    action go(c:cid) = {
        call foo(c)
    }
}
"""

MONITOR_IN_OBJECT_REFS = sorted(
    [
        ("foo", None, "foo", _line(MONITOR_IN_OBJECT, "call foo")),
        ("foo", None, "o.bar", _line(MONITOR_IN_OBJECT, "call bar")),
        (
            "o.go",
            _line(MONITOR_IN_OBJECT, "action go"),
            "foo",
            _line(MONITOR_IN_OBJECT, "call foo", 1),
        ),
    ],
    key=repr,
)

# Actions whose first statement is below their declaration line: Ivy gives such
# an ActionDecl its body's line, the row its declaration's.
SOURCE_LINES = """#lang ivy1.7

type cid

action log(c:cid)
action a(c:cid) = { call log(c) }
action b(c:cid) =
{
    call log(c)
}
action d(c:cid) = {

    call log(c)
}
object o = {
    action e(c:cid) = {
        # a comment first
        call log(c)
    }
}
"""

COMMENTED = """#lang ivy1.7

type cid

action foo(c:cid)
action bar(c:cid)

action go(c:cid) = {
    # call foo(c)
    call bar(c)
}
"""

# A bodiless action directly before a section block, as in the `*_utils` files:
# the block's `{` is no body of the action's.
IMPLEMENTATION_SECTION = """#lang ivy1.7

type cid

action log(c:cid)
action send(c:cid)
action idle(c:cid)

implementation {
    implement send {
        call log(c)
    }
}
"""

SPECIFICATION_SECTION = """#lang ivy1.7

type cid

action log(c:cid)
action recv(c:cid)
action idle(c:cid)

specification {
    before recv {
        call log(c)
    }
}
"""

FIXTURES = {
    "objects": (OBJECTS, OBJECTS_REFS),
    "misc": (MISC, MISC_REFS),
    "isolate": (ISOLATE, ISOLATE_REFS),
    "monitor_in_object": (MONITOR_IN_OBJECT, MONITOR_IN_OBJECT_REFS),
    "implementation_section": (
        IMPLEMENTATION_SECTION,
        [("send", None, "log", _line(IMPLEMENTATION_SECTION, "call log"))],
    ),
    "specification_section": (
        SPECIFICATION_SECTION,
        [("recv", None, "log", _line(SPECIFICATION_SECTION, "call log"))],
    ),
}


def _tier1(source: str):
    from ivy_lsp.core.parsing.tiered_extractor import TieredExtractor

    result = TieredExtractor().extract(source, PATH)
    assert result.tier_used == 1
    return result


def _references(source: str, path: str):
    """The references one path makes; the regex path reads the tier-1 rows."""
    result = _tier1(source)
    if path == "parser":
        return result.references
    return extract_references_regex(source, PATH, result.symbols)


def _row_lines(symbols):
    """Each action row's line by its qualified name, as the model names it."""
    lines = {}

    def walk(rows, prefix):
        for row in rows:
            qname = f"{prefix}.{row.name}" if prefix else row.name
            if row.decl_keyword == "action":
                lines[qname] = row.range[0]
            walk(row.children, qname)

    walk(symbols, "")
    return lines


@pytest.mark.parametrize("path", ["parser", "regex"])
class TestBothPaths:
    """Each path gives the same references for the same text."""

    @pytest.mark.unit
    @pytest.mark.parametrize("fixture", sorted(FIXTURES))
    def test_references(self, path, fixture):
        source, expected = FIXTURES[fixture]
        assert _rows(_references(source, path)) == expected

    @pytest.mark.unit
    def test_source_line_is_the_row_line(self, path):
        result = _tier1(SOURCE_LINES)
        refs = _references(SOURCE_LINES, path)
        row_lines = _row_lines(result.symbols)
        assert {r.source_name: r.source_line for r in refs} == {
            "a": _line(SOURCE_LINES, "action a"),
            "b": _line(SOURCE_LINES, "action b"),
            "d": _line(SOURCE_LINES, "action d"),
            "o.e": _line(SOURCE_LINES, "action e"),
        }
        for ref in refs:
            assert ref.source_line == row_lines[ref.source_name]

    @pytest.mark.unit
    @pytest.mark.parametrize("fixture", ["implementation", "specification"])
    def test_a_bodiless_action_before_a_section_owns_nothing(self, path, fixture):
        source, _ = FIXTURES[f"{fixture}_section"]
        refs = _references(source, path)
        assert refs
        assert all(r.source_name != "idle" for r in refs)
        assert all(r.source_line is None for r in refs)

    @pytest.mark.unit
    def test_a_commented_out_call_makes_no_reference(self, path):
        assert _rows(_references(COMMENTED, path)) == [
            (
                "go",
                _line(COMMENTED, "action go"),
                "bar",
                _line(COMMENTED, "call bar"),
            )
        ]


@pytest.mark.unit
@pytest.mark.parametrize(
    "source",
    [
        OBJECTS,
        MISC,
        ISOLATE,
        MONITOR_IN_OBJECT,
        SOURCE_LINES,
        COMMENTED,
        IMPLEMENTATION_SECTION,
        SPECIFICATION_SECTION,
    ],
    ids=[
        "objects",
        "misc",
        "isolate",
        "monitor_in_object",
        "lines",
        "commented",
        "implementation_section",
        "specification_section",
    ],
)
def test_the_two_paths_agree(source):
    def triples(refs):
        return {(r.source_name, r.source_line, r.target_name) for r in refs}

    assert triples(_references(source, "parser")) == triples(
        _references(source, "regex")
    )


def _copy_references(files, scope_of=None):
    from ivy_lsp.core.parsing.reference_extraction import extract_copy_references

    return extract_copy_references(
        {path: (text, result.symbols) for path, (text, result) in files.items()},
        scope_of,
    )


def _declaring(action: str) -> str:
    """A file declaring ``action`` and a module ``ep`` whose ``go`` calls it."""
    return (
        f"#lang ivy1.7\n\naction {action}(n:bool) = {{}}\n\nmodule ep = {{\n"
        f"    action go(b:bool) = {{\n        call {action}(b)\n    }}\n}}\n"
    )


# One module name declared in two files, each included by one instance's file.
TWO_DECLARATIONS = {
    "one.ivy": _declaring("recv_one"),
    "two.ivy": _declaring("recv_two"),
    "use_one.ivy": "#lang ivy1.7\n\ninclude one\n\ninstance a : ep\n",
    "use_two.ivy": "#lang ivy1.7\n\ninclude two\n\ninstance b : ep\n",
}


class TestModuleCopies:
    """A call in a module's body is each copy's, read where its instance is written."""

    @pytest.mark.unit
    def test_each_copy_reads_as_the_parser_reads_it(self, tmp_path):
        # Not the source line: the parser path gives a copy's calls line 0, which
        # ``wire_calls`` reads as the nearest node above the call.
        def triples(refs):
            return {
                (os.path.basename(r.file_path), r.source_name, r.target_name, r.line)
                for r in refs
            }

        files = extracted_files(tmp_path)
        parser = [ref for _, result in files.values() for ref in result.references]
        assert triples(_copy_references(files)) == triples(parser)

    @pytest.mark.unit
    def test_a_copys_reference_carries_its_instance_line(self, tmp_path):
        files = extracted_files(tmp_path)
        uses = str(tmp_path / "uses.ivy")
        line = _line(MODULE_USES, "instance a")
        refs = [r for r in _copy_references(files) if r.line == line]
        assert {(r.source_name, r.source_line, r.target_name) for r in refs} == {
            ("a.behavior", line, "a.set_ep"),
            ("a.behavior", line, "recv_x"),
            ("a.behavior", line, "target"),
            ("a.set_ep", None, "recv_x"),
        }
        assert {(r.file_path, r.kind) for r in refs} == {(uses, "call")}

    @pytest.mark.unit
    def test_a_nested_copy_carries_the_outer_instance_line(self, tmp_path):
        line = _line(MODULE_USES, "instance o")
        refs = _copy_references(extracted_files(tmp_path))
        assert {
            (r.line, r.source_line, r.target_name)
            for r in refs
            if r.source_name == "o.i.go"
        } == {(line, line, "recv_x")}

    @pytest.mark.unit
    def test_an_instantiate_copy_takes_its_objects_prefix(self, tmp_path):
        line = _line(MODULE_USES, "instantiate plain")
        refs = _copy_references(extracted_files(tmp_path))
        assert {
            (r.source_name, r.source_line, r.target_name)
            for r in refs
            if r.line == line
        } == {("z.go", line, "recv_x")}

    @pytest.mark.unit
    def test_of_two_declarations_the_file_scopes_one_is_read(self, tmp_path):
        files = extracted_files(tmp_path, TWO_DECLARATIONS)
        includes = {"use_one.ivy": "one.ivy", "use_two.ivy": "two.ivy"}

        def scope_of(path):
            own = os.path.basename(path)
            return {path, str(tmp_path / includes.get(own, own))}

        refs = _copy_references(files, scope_of)
        assert {(r.source_name, r.target_name) for r in refs} == {
            ("a.go", "recv_one"),
            ("b.go", "recv_two"),
        }

    @pytest.mark.unit
    def test_of_two_declarations_none_is_read_without_a_file_scope(self, tmp_path):
        assert _copy_references(extracted_files(tmp_path, TWO_DECLARATIONS)) == []


def _row(name, keyword, line, children=(), detail=None):
    """A row as Tier 1 stores it, built by hand."""
    return IvySymbol(
        name=name,
        kind=SymbolKind.Method,
        range=(line, 0, line, 0),
        children=list(children),
        detail=detail,
        decl_keyword=keyword,
    )


# Rows no Ivy parse gives: a module that instantiates itself (Ivy refuses it), and a
# copy's own ``module`` row with a row-less ``{`` after the instance line.
SELF_COPY = "#lang ivy1.7\n\naction recv_x(n:bool) = {}\n\nmodule m = {\n"
SELF_COPY += "    instantiate m\n    action go(b:bool) = {\n        call recv_x(b)\n"
SELF_COPY += "    }\n}\n"
NESTED_MODULE = "#lang ivy1.7\n\naction target(x:bool) = {}\n\nmodule outer = {\n"
NESTED_MODULE += "    instance i : inner\n}\n"
ROWLESS_BRACE = "#lang ivy1.7\n\ninstance o : outer\nobject q = {\n"
ROWLESS_BRACE += "    action go(b:bool) = {\n        call target(b)\n    }\n}\n"
MODULE_LINE = "#lang ivy1.7\n\ninstance o : outer\nmodule other = {\n"
MODULE_LINE += "    action go(b:bool) = {\n        call target(b)\n    }\n}\n"
INSTANTIATE_LINE = "#lang ivy1.7\n\nobject z = {\n    instantiate outer\n}\n"
INSTANTIATE_LINE += "object q = {\n    action go(b:bool) = {\n        call target(b)\n"
INSTANTIATE_LINE += "    }\n}\n"


class TestModuleCopiesOfHandBuiltRows:
    """The copy step on rows Ivy never gives, for the guards no fixture reaches."""

    @pytest.mark.unit
    def test_a_module_instantiating_itself_is_read_once(self):
        files = {
            "/x/m.ivy": (
                SELF_COPY,
                [_row("recv_x", "action", 2), _row("m", "module", 4)],
            ),
            "/x/u.ivy": (
                "#lang ivy1.7\n\ninstance a : m\n",
                [
                    _row(
                        "a",
                        "instance",
                        2,
                        [_row("go", "action", 2, detail="(b:bool)")],
                    )
                ],
            ),
        }
        from ivy_lsp.core.parsing.reference_extraction import extract_copy_references

        refs = extract_copy_references(files)
        assert [(r.source_name, r.target_name) for r in refs] == [("a.go", "recv_x")]

    @pytest.mark.unit
    def test_a_copys_module_row_declares_no_module(self):
        nested = _row("i", "object", 2, [_row("go", "action", 2, detail="(b:bool)")])
        copy = _row("o", "instance", 2, [_row("inner", "module", 2), nested])
        files = {
            "/x/m.ivy": (
                NESTED_MODULE,
                [_row("target", "action", 2), _row("outer", "module", 4)],
            ),
            "/x/u.ivy": (ROWLESS_BRACE, [copy]),
        }
        from ivy_lsp.core.parsing.reference_extraction import extract_copy_references

        assert extract_copy_references(files) == []

    @pytest.mark.unit
    def test_a_copys_module_row_on_a_module_line_declares_none(self):
        # The copy's ``inner`` row sits on a line that declares another module:
        # only its place under the ``instance`` row says it is no declaration.
        nested = _row("i", "object", 2, [_row("go", "action", 2, detail="(b:bool)")])
        copy = _row("o", "instance", 2, [_row("inner", "module", 3), nested])
        files = {
            "/x/m.ivy": (
                NESTED_MODULE,
                [_row("target", "action", 2), _row("outer", "module", 4)],
            ),
            "/x/u.ivy": (MODULE_LINE, [copy, _row("other", "module", 3)]),
        }
        from ivy_lsp.core.parsing.reference_extraction import extract_copy_references

        assert extract_copy_references(files) == []

    @pytest.mark.unit
    def test_an_instantiate_copys_module_row_declares_none(self):
        # An ``instantiate`` copy's ``inner`` row hangs under the object, on the
        # ``instantiate`` line: only that line's text says it is no declaration.
        nested = _row("i", "object", 3, [_row("go", "action", 3, detail="(b:bool)")])
        scope = _row("z", "object", 2, [_row("inner", "module", 3), nested])
        files = {
            "/x/m.ivy": (
                NESTED_MODULE,
                [_row("target", "action", 2), _row("outer", "module", 4)],
            ),
            "/x/u.ivy": (INSTANTIATE_LINE, [scope]),
        }
        from ivy_lsp.core.parsing.reference_extraction import extract_copy_references

        assert extract_copy_references(files) == []
