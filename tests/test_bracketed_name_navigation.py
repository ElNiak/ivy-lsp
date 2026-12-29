"""Navigation at a name written with brackets, read as Ivy's parser reads it.

Ivy's parser drops the brackets round a term and joins a bracketed term with the name
after its dot: ``var q := (p)`` is the copy ``var q := p``, and ``(s).next(c)`` is the
call ``s.next(c)``. Go-to-definition and hover answer as they do at the same text
written without brackets, as the ``CALLS`` edges of
``tests/test_calls_only_edges.py``'s bracketed sections reach it. ``NAV_BRACKETS``
declares a decoy of each member's name first, the row a lookup by the word ranks
first, so an answer by the word alone is never the member's row.
"""

from __future__ import annotations

import ivy.ivy_ast  # noqa: F401
import pytest
from lsprotocol import types as lsp

from ivy_lsp.infra.utils.scope_ranking import FileScope
from ivy_lsp.infra.utils.symbol_resolver import ensure_deep_parsed
from ivy_lsp.lsp.navigation.hover import format_hover_content
from ivy_lsp.lsp.navigation.method_call_rows import method_call_rows
from tests.helpers.navigation_requests import (
    as_locations,
    cursor_at,
    definition_at,
    hover_text,
    index_files,
)

pytestmark = pytest.mark.unit

# Each bracketed form sits beside the same text without brackets, in an action of its
# own, and each statement is written once. `other(s).next(c)` is no bracketed name: the
# brackets are the function's argument list, and Ivy compiles the call on the function's
# result, of sort `far`, never on its argument, of sort `seq`.
NAV_BRACKETS = """#lang ivy1.7

type idx

object decoy = {
    action next(y:idx)
    action poke(y:idx)
}

object leaf = {
    type this
    action poke(x:this)
}

object seq = {
    type this
    action next(s:this, c:idx) returns (r:leaf)
    action poke(x:this)
}

object rec = {
    type this = struct {
        g : leaf,
        q : seq
    }
    action poke(x:this)
}

object far = {
    type this
    action next(s:this, c:idx) returns (r:leaf)
}

function other(X:seq) : far

object user = {
    action by_copy(p:leaf) = {
        var wa := (p);
        call wa.poke
    }
    action by_plain_copy(p:leaf) = {
        var wz := p;
        call wz.poke
    }
    action by_two_pairs(p:leaf) = {
        var wg := ((p));
        call wg.poke
    }
    action by_joined_field(r:rec) = {
        var ja := (r).g;
        call ja.poke
    }
    action by_name(s:seq, c:idx) returns (r:leaf) = {
        r := (s).next(c)
    }
    action by_plain_name(s:seq, d:idx) returns (r:leaf) = {
        r := s.next(d)
    }
    action by_field(p:rec, c:idx) returns (r:leaf) = {
        r := (p).q.next(c)
    }
    action by_plain_field(p:rec, d:idx) returns (r:leaf) = {
        r := p.q.next(d)
    }
    action by_dotted_head(p:rec, e:idx) returns (r:leaf) = {
        r := (p.q).next(e)
    }
    action by_split_head(p:rec, f:idx) returns (r:leaf) = {
        r := (p.q
        ).next(f)
    }
    action by_argument_list(s:seq, c:idx) returns (r:leaf) = {
        r := other(s).next(c)
    }
}
"""


@pytest.fixture
def brackets(tmp_path):
    """Index ``NAV_BRACKETS`` as ``brackets.ivy``; give the indexer and the path."""
    return (
        index_files(tmp_path, {"brackets.ivy": NAV_BRACKETS}),
        tmp_path / "brackets.ivy",
    )


def _row(indexer, path, qualified_name: str):
    """Return the one row of *qualified_name*, the file parsed in full first."""
    ensure_deep_parsed(indexer, str(path))
    rows = indexer.lookup_symbol(qualified_name) or []
    assert len(rows) == 1, (qualified_name, rows)
    return rows[0]


def _first_letter(statement: str, written: str) -> lsp.Position:
    """Return the position of *written*'s first letter in *statement*.

    Args:
        statement: The statement, as its line reads without indentation.
        written: Text the statement holds; the cursor goes on its first letter.

    Returns:
        The 0-based line of the statement and that letter's column.
    """
    lines = NAV_BRACKETS.split("\n")
    line = next(i for i, each in enumerate(lines) if each.strip() == statement)
    return lsp.Position(line, lines[line].index(written))


class TestTheFixture:
    def test_the_decoy_comes_before_every_member(self):
        decoy = NAV_BRACKETS.index("object decoy =")
        for holder in ("leaf", "seq", "rec", "far"):
            assert decoy < NAV_BRACKETS.index(f"object {holder} =")


class TestALocalInitialisedInBrackets:
    """At a call through a local initialised in brackets, its sort's member.

    The local is typed as the initialiser without brackets types it, so the
    method-call resolver answers ``leaf.poke``, never the lookup by the word,
    whose decoy ranks first.
    """

    CALLS = [
        pytest.param("call wa.poke", id="a_copy_wrapped_whole"),
        pytest.param("call wg.poke", id="a_copy_in_two_pairs"),
        pytest.param("call ja.poke", id="a_bracketed_name_then_a_field"),
        pytest.param("call wz.poke", id="the_copy_without_brackets"),
    ]

    @pytest.mark.parametrize("statement", CALLS)
    def test_definition_lands_on_the_initialisers_sorts_member(
        self, brackets, statement
    ):
        indexer, path = brackets
        answer = definition_at(
            indexer, path, cursor_at(NAV_BRACKETS, statement, "poke")
        )
        assert answer == as_locations([_row(indexer, path, "leaf.poke")])

    @pytest.mark.parametrize("statement", CALLS)
    def test_hover_shows_the_initialisers_sorts_member(self, brackets, statement):
        indexer, path = brackets
        at = cursor_at(NAV_BRACKETS, statement, "poke")
        value = hover_text(indexer, path, at.line, at.character)
        assert value == format_hover_content(_row(indexer, path, "leaf.poke").symbol)


class TestACallThroughABracketedName:
    """At ``(s).next(c)``, what ``s.next(c)`` answers at the same written part.

    The scan reads the joined name with its whole span, so the cursor on the
    member, on the bracketed first part, or on a part in between answers as it
    does in the name written without brackets.
    """

    def test_definition_at_the_member_lands_on_the_names_sorts_member(self, brackets):
        indexer, path = brackets
        member = as_locations([_row(indexer, path, "seq.next")])
        at = cursor_at(NAV_BRACKETS, "r := (s).next(c)", "next")
        assert definition_at(indexer, path, at) == member
        # The same text without brackets.
        twin = cursor_at(NAV_BRACKETS, "r := s.next(d)", "next")
        assert definition_at(indexer, path, twin) == member

    def test_hover_at_the_member_shows_the_names_sorts_member(self, brackets):
        indexer, path = brackets
        at = cursor_at(NAV_BRACKETS, "r := (s).next(c)", "next")
        value = hover_text(indexer, path, at.line, at.character)
        assert value == format_hover_content(_row(indexer, path, "seq.next").symbol)

    def test_the_members_last_letter_is_inside_the_name(self, brackets):
        """The name's span runs to its last part's end, its brackets and dot counted."""
        indexer, path = brackets
        first = cursor_at(NAV_BRACKETS, "r := (s).next(c)", "next")
        last = lsp.Position(first.line, first.character + len("next") - 1)
        assert definition_at(indexer, path, last) == as_locations(
            [_row(indexer, path, "seq.next")]
        )

    def test_the_bracketed_first_part_answers_as_the_plain_first_part(self, brackets):
        indexer, path = brackets
        lines = NAV_BRACKETS.split("\n")
        scope = FileScope.of(indexer, str(path))
        ensure_deep_parsed(indexer, str(path))
        at = _first_letter("r := (s).next(c)", "s).next")
        rows = method_call_rows(indexer, str(path), at, lines, scope).rows
        twin = _first_letter("r := s.next(d)", "s.next")
        assert as_locations(rows) == as_locations(
            method_call_rows(indexer, str(path), twin, lines, scope).rows
        )
        assert as_locations(rows) == as_locations([_row(indexer, path, "seq.next")])

    @pytest.mark.parametrize(
        "statement",
        [
            pytest.param("r := (p).q.next(c)", id="a_bracketed_first_part"),
            pytest.param("r := (p.q).next(e)", id="a_bracketed_dotted_name"),
            pytest.param("r := (p.q", id="a_bracket_closed_a_line_on"),
        ],
    )
    def test_a_part_in_between_answers_the_field(self, brackets, statement):
        indexer, path = brackets
        lines = NAV_BRACKETS.split("\n")
        scope = FileScope.of(indexer, str(path))
        ensure_deep_parsed(indexer, str(path))
        at = cursor_at(NAV_BRACKETS, statement, "q")
        rows = method_call_rows(indexer, str(path), at, lines, scope).rows
        twin = cursor_at(NAV_BRACKETS, "r := p.q.next(d)", "q")
        plain = method_call_rows(indexer, str(path), twin, lines, scope).rows
        assert plain, "the plain field chain answers its field"
        assert as_locations(rows) == as_locations(plain)
        # Never the call's member, which the word alone would ask for.
        assert as_locations(rows) != as_locations([_row(indexer, path, "seq.next")])

    @pytest.mark.parametrize(
        "statement",
        [
            pytest.param("r := (p).q.next(c)", id="a_bracketed_first_part"),
            pytest.param("r := (p.q).next(e)", id="a_bracketed_dotted_name"),
        ],
    )
    def test_the_member_after_a_field_lands_on_the_fields_sorts_member(
        self, brackets, statement
    ):
        indexer, path = brackets
        at = cursor_at(NAV_BRACKETS, statement, "next")
        assert definition_at(indexer, path, at) == as_locations(
            [_row(indexer, path, "seq.next")]
        )


class TestAnArgumentListIsNoBracketedName:
    """A member after a function's argument list is no call through its argument."""

    def test_the_member_is_not_the_arguments_sorts(self, brackets):
        indexer, path = brackets
        lines = NAV_BRACKETS.split("\n")
        scope = FileScope.of(indexer, str(path))
        ensure_deep_parsed(indexer, str(path))
        member = as_locations([_row(indexer, path, "seq.next")])
        at = cursor_at(NAV_BRACKETS, "r := other(s).next(c)", "next")
        rows = method_call_rows(indexer, str(path), at, lines, scope).rows
        assert as_locations(rows) != member
        # Positive control: the argument's name in brackets of its own is that call.
        control = cursor_at(NAV_BRACKETS, "r := (s).next(c)", "next")
        rows = method_call_rows(indexer, str(path), control, lines, scope).rows
        assert as_locations(rows) == member


class TestAPlainWordAsksTheScanNothing:
    """A word that is no part of a dotted or bracketed name pays for no scan."""

    def test_only_a_part_of_a_bracketed_name_asks_the_scan(self, brackets, monkeypatch):
        import ivy_lsp.lsp.navigation.method_call_rows as resolver

        indexer, path = brackets
        lines = NAV_BRACKETS.split("\n")
        scope = FileScope.of(indexer, str(path))
        ensure_deep_parsed(indexer, str(path))
        scan = getattr(resolver, "method_call_written_at", None)
        asked = []

        def recorded(*args):
            asked.append(args[3:])
            return scan(*args)

        monkeypatch.setattr(resolver, "method_call_written_at", recorded, raising=False)
        # The argument `d` of `s.next(d)`: one word, no dot, no bracketed name.
        plain = _first_letter("r := s.next(d)", "d)")
        assert method_call_rows(indexer, str(path), plain, lines, scope).rows == []
        assert asked == []
        # Positive control: the member of a bracketed name asks it, once.
        member = cursor_at(NAV_BRACKETS, "r := (s).next(c)", "next")
        rows = method_call_rows(indexer, str(path), member, lines, scope).rows
        assert as_locations(rows) == as_locations([_row(indexer, path, "seq.next")])
        assert len(asked) == 1
