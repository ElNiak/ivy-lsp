"""Navigation at a method call through a value (engine-landing 412).

A call written ``v.m(…)`` names the member ``m`` of ``v``'s sort, found as Ivy's
compiler finds it: ``S.m`` when the sort ``S`` declares it, else its parent's
(``S`` minus its last dotted part, plus ``.m``). Go-to-definition and hover at
``v.m`` answer that member, whatever its kind and wherever the call is written; on
a receiver whose sort has variants they answer the sort's own member alone; through
a struct field (``p.payload.append``) they answer the member of the field's sort
(engine-landing 414; ``tests/test_field_navigation.py`` walks longer chains); on a
receiver whose sort is unknown they answer what the name's own lookup answers, as
before.

The tests read ``NAV_METHODS`` (``tests/helpers/navigation_texts.py``):
``METHODS``, whose receivers ``tests/test_calls_only_edges.py``'s method-call section
reads for their ``CALLS`` edges, with a decoy of each member's name declared before
the modules, the row a lookup by the bare name ranks first.
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import ivy.ivy_ast  # noqa: F401
import pytest
from lsprotocol import types as lsp

from ivy_lsp.core.parsing.tiered_extractor import TieredExtractor
from ivy_lsp.infra.utils.position_utils import make_range, word_at_position
from ivy_lsp.infra.utils.scope_ranking import FileScope, rank_label_rows
from ivy_lsp.infra.utils.symbol_resolver import ensure_deep_parsed, lookup_in_file_scope
from ivy_lsp.lsp.navigation.definition import jump_rows
from ivy_lsp.lsp.navigation.hover import format_hover_content
from ivy_lsp.lsp.navigation.implementation import goto_implementation
from tests.helpers.navigation_requests import (
    Answer,
    as_locations,
    cursor_at,
    definition_at,
    definition_of,
    hover_text,
    index_files,
    row_location,
)
from tests.helpers.navigation_texts import METHODS, NAV_METHODS

pytestmark = pytest.mark.unit


# The calls of ``stream_data.append``: the line that opens the body holding each
# call, and the call's statement.
APPEND_SITES = [
    pytest.param("action by_formal(", "r := s.append(c)", id="formal"),
    pytest.param("action by_local(", "v := v.append(c)", id="local"),
    pytest.param("action by_state(", "sv := sv.append(c)", id="state"),
    pytest.param("action by_inferred(", "w := w.append(c)", id="inferred"),
    pytest.param("after init {", "sv := sv.append(c)", id="after_init"),
]


def _at(holder: str, statement: str, member: str) -> lsp.Position:
    """Return the position of a call's member in ``NAV_METHODS``.

    Args:
        holder: Text of the line that opens the body holding the call.
        statement: The call's statement, as its line reads without indentation;
            the first such line after the holder's is the one.
        member: The member's name, written after the receiver and a dot.

    Returns:
        The 0-based line of the statement and the column of the member's name.
    """
    lines = NAV_METHODS.split("\n")
    start = next(i for i, text in enumerate(lines) if holder in text)
    line = next(
        i for i in range(start + 1, len(lines)) if lines[i].strip() == statement
    )
    return lsp.Position(line, lines[line].index("." + member) + 1)


@pytest.fixture
def indexed(tmp_path):
    """Index ``NAV_METHODS`` as ``methods.ivy``; give the indexer and the path."""
    return index_files(tmp_path, {"methods.ivy": NAV_METHODS}), tmp_path / "methods.ivy"


class TestTheFixture:
    def test_the_decoys_come_before_the_modules_and_the_text_parses(self, tmp_path):
        assert NAV_METHODS != METHODS
        assert NAV_METHODS.index("object decoy") < NAV_METHODS.index("module arr(")
        path = tmp_path / "methods.ivy"
        path.write_text(NAV_METHODS)
        result = TieredExtractor().extract(NAV_METHODS, str(path))
        assert result.tier_used == 1, result.errors


class TestDefinitionAtAMethodCall:
    """Go-to-definition at ``v.m`` lists the member of ``v``'s sort alone.

    Each copy's row sits on its own ``instance`` line, where Ivy places it, so a
    location tells ``stream_data.append`` from ``tdata.append``; hover's
    signature tells them apart too (``TestHoverAtAMethodCall``).
    """

    @pytest.mark.parametrize("holder,statement", APPEND_SITES)
    def test_a_call_of_append_lists_the_receivers_sorts_member(
        self, indexed, holder, statement
    ):
        indexer, path = indexed
        answer = definition_at(indexer, path, _at(holder, statement, "append"))
        assert answer == row_location(indexer, path, "stream_data.append")

    def test_an_instances_named_sort_lists_the_row_on_its_instance_line(self, indexed):
        # `x := x.append(c)`, with `x:tdata.t`: the `tdata.append` row, on the
        # `instance tdata` line, where Ivy places the copy (engine-landing 416).
        indexer, path = indexed
        answer = definition_at(
            indexer, path, _at("action by_tsort(", "x := x.append(c)", "append")
        )
        instance = "instance tdata : arr_t(pos,byte)"
        line = NAV_METHODS.split("\n").index(instance)
        assert answer == row_location(indexer, path, "tdata.append")
        assert answer.range == make_range(line, 0, line, len(instance))

    def test_a_function_member_is_listed_too(self, indexed):
        # `b := s.value(i)`: `stream_data.value` is a function.
        indexer, path = indexed
        answer = definition_at(
            indexer, path, _at("action by_function(", "b := s.value(i)", "value")
        )
        assert answer == row_location(indexer, path, "stream_data.value")

    def test_a_sort_without_the_member_lists_its_parents(self, indexed):
        # `call x.m`, with `x:o.t`: `o.t.m` is not declared, so `o.m`.
        indexer, path = indexed
        answer = definition_at(
            indexer, path, _at("action by_sibling(", "call x.m", "m")
        )
        assert answer == row_location(indexer, path, "o.m")

    def test_a_sort_with_variants_lists_its_own_member_alone(self, indexed):
        # `call f.handle`, with `f:frame`: `frame.handle`, never `frame.ack.handle`.
        indexer, path = indexed
        answer = definition_at(
            indexer, path, _at("action by_variant", "call f.handle", "handle")
        )
        assert answer == row_location(indexer, path, "frame.handle")


class TestHoverAtAMethodCall:
    """Hover at ``v.m`` shows the signature of the member of ``v``'s sort.

    A row's signature holds its parameters with the copy's sorts written in, so it
    names the member: ``append(a:stream_data, c:byte)`` is ``stream_data``'s and
    ``append(a:tdata.t, c:byte)`` is ``tdata``'s.
    """

    @pytest.mark.parametrize("holder,statement", APPEND_SITES)
    def test_a_call_of_append_shows_the_receivers_sorts_member(
        self, indexed, holder, statement
    ):
        indexer, path = indexed
        position = _at(holder, statement, "append")
        value = hover_text(indexer, path, position.line, position.character)
        assert "append(a:stream_data, c:byte)" in value
        # Neither the other copy's, nor the module's own, nor the decoy's.
        assert "a:tdata.t" not in value
        assert "a:this" not in value
        assert "append(c:byte)" not in value

    def test_a_function_member_shows_itself(self, indexed):
        indexer, path = indexed
        position = _at("action by_function(", "b := s.value(i)", "value")
        value = hover_text(indexer, path, position.line, position.character)
        assert "value(a:stream_data, i:pos)" in value
        assert "a:this" not in value
        assert "value(c:byte)" not in value

    def test_a_sort_without_the_member_shows_its_parents(self, indexed):
        indexer, path = indexed
        position = _at("action by_sibling(", "call x.m", "m")
        value = hover_text(indexer, path, position.line, position.character)
        assert "m(x:o.t)" in value

    def test_an_instances_named_sort_shows_that_instances_member(self, indexed):
        # `x := x.append(c)`, with `x:tdata.t`: `tdata.append`, never
        # `stream_data.append`, each on its own `instance` line.
        indexer, path = indexed
        position = _at("action by_tsort(", "x := x.append(c)", "append")
        value = hover_text(indexer, path, position.line, position.character)
        assert "append(a:tdata.t, c:byte)" in value
        assert "(a:stream_data" not in value

    def test_a_sort_with_variants_shows_its_own_member_alone(self, indexed):
        indexer, path = indexed
        position = _at("action by_variant", "call f.handle", "handle")
        value = hover_text(indexer, path, position.line, position.character)
        assert "handle(f:frame)" in value
        assert "(f:frame.ack)" not in value


class TestAStructFieldsSort:
    """A call through a struct field reaches the member of the field's sort.

    This flips 412's pin of the word's answer here (``TestAnUnknownSort``), red
    first. At ``p.payload.append`` (``p:pkt``) the step through ``payload`` names
    ``pkt.payload`` when declared, else its parent's ``payload``: ``type pkt =
    struct {…}`` is top-level, so Ivy names its field ``payload`` beside ``pkt``.
    The field's sort ``stream_data`` declares ``append``, so the answer is that row
    alone (engine-landing 414): neither the decoy's, which the lookup by the word
    ranks first, nor ``tdata``'s copy.
    """

    def test_definition_lists_the_fields_sorts_member(self, indexed):
        indexer, path = indexed
        position = _at("action by_field(", "var q := p.payload.append(c)", "append")
        answer = definition_at(indexer, path, position)
        assert answer == row_location(indexer, path, "stream_data.append")

    def test_hover_shows_the_fields_sorts_member(self, indexed):
        indexer, path = indexed
        position = _at("action by_field(", "var q := p.payload.append(c)", "append")
        value = hover_text(indexer, path, position.line, position.character)
        ensure_deep_parsed(indexer, str(path))
        rows = indexer.lookup_symbol("stream_data.append")
        assert len(rows) == 1, rows
        assert value == format_hover_content(rows[0].symbol)
        assert "append(a:stream_data, c:byte)" in value
        assert "function append(c:byte) : byte" not in value


class TestAModuleBodysMethodCall:
    """Pins D33's stated limitation: in a module's body navigation answers as today.

    At ``a := a.append(c)`` in ``module arr``'s ``push`` the stored edges resolve
    the call once per copy (``stream_data.push -> stream_data.append``), but the
    scan reads no module body, so hover and definition answer what the word's own
    lookup answers.
    """

    def test_the_scan_reads_no_call_in_a_modules_body(self, indexed):
        from ivy_lsp.core.parsing.reference_extraction import method_call_written_at

        indexer, path = indexed
        position = _at("module arr(", "a := a.append(c)", "append")
        ensure_deep_parsed(indexer, str(path))
        rows = indexer.get_symbols(str(path))
        assert (
            method_call_written_at(
                NAV_METHODS, str(path), rows, position.line, position.character
            )
            is None
        )
        # The control: a formal's call outside a module's body is read.
        control = _at("action by_formal(", "r := s.append(c)", "append")
        written = method_call_written_at(
            NAV_METHODS, str(path), rows, control.line, control.character
        )
        assert written is not None and written[0].target_name == "s.append"

    def test_definition_lists_the_words_jump_rows(self, indexed):
        indexer, path = indexed
        position = _at("module arr(", "a := a.append(c)", "append")
        answer = definition_at(indexer, path, position)
        ensure_deep_parsed(indexer, str(path))
        word = word_at_position(path.read_text().split("\n"), position)
        rows = jump_rows(
            indexer, word, str(path), position.line, FileScope.of(indexer, str(path))
        )
        assert rows, "the word's lookup lists no row"
        assert answer == as_locations(rows)
        # Today's answer outright: the decoy's row, then each copy's `append` row,
        # one location each (`test_module_copy_placement.py` pins their lines).
        assert answer == [
            row_location(indexer, path, "decoy.append"),
            row_location(indexer, path, "stream_data.append"),
            row_location(indexer, path, "tdata.append"),
        ]

    def test_hover_shows_the_words_first_ranked_row(self, indexed):
        indexer, path = indexed
        position = _at("module arr(", "a := a.append(c)", "append")
        value = hover_text(indexer, path, position.line, position.character)
        word = word_at_position(path.read_text().split("\n"), position)
        scope = FileScope.of(indexer, str(path))
        ranked = rank_label_rows(
            lookup_in_file_scope(indexer, word, str(path), position.line, scope),
            str(path),
            scope.scope_files,
            resolver=scope.resolver,
            cursor=(str(path), position.line),
            scope=scope,
        )
        assert ranked, "the word's lookup ranks no row"
        assert value == format_hover_content(ranked[0].symbol)
        # Today's answer outright: the decoy's signature.
        assert "function append(c:byte) : byte" in value


class TestGoToImplementationAtAMethodCall:
    """Pin: go-to-implementation at ``v.m`` answers as it did before method calls.

    With no monitor of the word, it falls back to go-to-definition's lookup by the
    word, without the method-call step, which only hover and definition take.
    """

    def test_its_definition_fallback_lists_the_words_rows(self, indexed):
        indexer, path = indexed
        position = _at("action by_formal(", "r := s.append(c)", "append")
        lines = path.read_text().split("\n")
        answer = goto_implementation(indexer, str(path), position, lines)
        # The word's lookup: the decoy's row, then each copy's `append` row, one
        # location each (`test_module_copy_placement.py` pins their lines).
        assert answer == [
            row_location(indexer, path, "decoy.append"),
            row_location(indexer, path, "stream_data.append"),
            row_location(indexer, path, "tdata.append"),
        ]


def _row_location_in(indexer, files: List[Path], qualified_name: str, path: Path):
    """Return the location of *qualified_name*'s one row in file *path*.

    Args:
        indexer: The workspace indexer.
        files: Every file to parse in full first, as a navigation request does.
        qualified_name: The row's qualified name.
        path: The file holding the row wanted among the name's rows.

    Returns:
        The row's location, as ``goto_definition`` writes it.
    """
    for each in files:
        ensure_deep_parsed(indexer, str(each))
    rows = [
        row
        for row in indexer.lookup_symbol(qualified_name)
        if Path(row.filepath) == path
    ]
    assert len(rows) == 1, (qualified_name, path, rows)
    return as_locations(rows)


def _as_list(answer: Answer) -> List[lsp.Location]:
    """Return an answer as a list of locations; none is the empty list."""
    if answer is None:
        return []
    return answer if isinstance(answer, list) else [answer]


# A one-part sort `s` with no member `m`, and `m` declared only inside objects: the
# bare name `m` is no top-level row, so the indexer's lookup of it answers the nested
# rows. `decoy.m` is an object (no member) and `o.m` is an action.
NESTED_ONLY = """#lang ivy1.7

type s

object decoy = {
    object m = {
        type t
    }
}

object o = {
    action m(x:s)
}

object user = {
    action go(v:s) = {
        call v.m
    }
}
"""

# The same, with `m` also declared at the top level: the bare name is a member.
TOP_LEVEL_TOO = NESTED_ONLY.replace(
    "object user = {", "action m(x:s)\n\nobject user = {", 1
)

# A member `s.m` with a monitor `after s.m` written for it, and a decoy `m` before.
MONITORED = """#lang ivy1.7

type byte

object decoy = {
    action m(c:byte)
}

object s = {
    type this
    action m(x:this)
}

after s.m {
    var g : byte;
}

object user = {
    action go(v:s) = {
        call v.m
    }
}
"""


class TestTheRowsOfTheMember:
    """Pins: which rows of the member a call names the answer lists."""

    def test_a_bare_name_held_only_by_nested_rows_is_not_a_member(self, tmp_path):
        # `v:s`, a one-part sort: `s.m` is undeclared, and so is the bare `m`,
        # which only `decoy.m` and `o.m` hold, nested. No row holds the member's
        # name, as the sort's own or beside the sort, so the sort's own row
        # answers and hover says no declaration of the member was found. Neither
        # nested row is listed; `o.m` would be the bare name taken as a member.
        (tmp_path / "nested").mkdir()
        (tmp_path / "top").mkdir()
        nested = index_files(tmp_path / "nested", {"a.ivy": NESTED_ONLY})
        path = tmp_path / "nested" / "a.ivy"
        answer = definition_of(nested, path, NESTED_ONLY, "call v.m", "m")
        assert answer == row_location(nested, path, "s")
        assert answer != row_location(nested, path, "decoy.m")
        assert answer != row_location(nested, path, "o.m")
        at = cursor_at(NESTED_ONLY, "call v.m", "m")
        value = hover_text(nested, path, at.line, at.character)
        assert "*Member `m` of this sort: no declaration of it was found*" in value
        # Positive control: with a top-level `m`, the bare name is a member and
        # the call lists it alone.
        top = index_files(tmp_path / "top", {"a.ivy": TOP_LEVEL_TOO})
        top_path = tmp_path / "top" / "a.ivy"
        answer = definition_of(top, top_path, TOP_LEVEL_TOO, "call v.m", "m")
        assert answer == row_location(top, top_path, "m")

    def test_a_monitor_named_as_the_member_is_not_the_member(self, tmp_path):
        indexer = index_files(tmp_path, {"a.ivy": MONITORED})
        path = tmp_path / "a.ivy"
        answer = definition_of(indexer, path, MONITORED, "call v.m", "m")
        ensure_deep_parsed(indexer, str(path))
        rows = indexer.lookup_symbol("s.m")
        keywords = sorted(row.symbol.decl_keyword for row in rows)
        assert keywords == ["action", "after"], keywords
        member = [row for row in rows if row.symbol.decl_keyword == "action"]
        monitor = [row for row in rows if row.symbol.decl_keyword == "after"]
        # The member's row alone (the positive control), without the monitor's row,
        # which the name `s.m` also holds, and without the decoy's.
        assert answer == as_locations(member)
        assert as_locations(monitor) not in _as_list(answer)


# `s.m` is declared in `lib.ivy` and again in `main.ivy`, which includes it.
LIB_S = """#lang ivy1.7

type byte

object s = {
    type this
    action m(x:this)
}
"""

# A decoy `m` comes before `s`: a lookup by the bare name ranks it first.
MAIN_BOTH = """#lang ivy1.7

include lib

object decoy = {
    action m(c:byte)
}

object s = {
    type this
    action m(x:this)
}

object user = {
    action go(v:s) = {
        call v.m
    }
}
"""

# `s.m` is declared only in `lib.ivy`.
MAIN_ONLY_THE_LIBS = """#lang ivy1.7

include lib

object decoy = {
    action m(c:byte)
}

object user = {
    action go(v:s) = {
        call v.m
    }
}
"""


class TestTheFilesOfTheMember:
    """Pins: the cursor's file is searched first, then the file scope."""

    def test_the_cursors_file_is_searched_before_the_scope(self, tmp_path):
        indexer = index_files(tmp_path, {"lib.ivy": LIB_S, "main.ivy": MAIN_BOTH})
        main, lib = tmp_path / "main.ivy", tmp_path / "lib.ivy"
        answer = definition_of(indexer, main, MAIN_BOTH, "call v.m", "m")
        # The decoy: the library's row of `s.m` is in the scope and is a member
        # too. The answer is the cursor's file's row alone.
        own = _row_location_in(indexer, [main, lib], "s.m", main)
        other = _row_location_in(indexer, [main, lib], "s.m", lib)
        assert own != other
        assert answer == own

    def test_a_member_declared_only_in_another_file_of_the_scope_is_found(
        self, tmp_path
    ):
        indexer = index_files(
            tmp_path, {"lib.ivy": LIB_S, "main.ivy": MAIN_ONLY_THE_LIBS}
        )
        main, lib = tmp_path / "main.ivy", tmp_path / "lib.ivy"
        answer = definition_of(indexer, main, MAIN_ONLY_THE_LIBS, "call v.m", "m")
        # The decoy: the word's own lookup lists the decoy's row before the
        # library's; the member is the library's row alone.
        assert answer == _row_location_in(indexer, [main, lib], "s.m", lib)


# A decoy `append` (a function, as in ``DECOYS``) comes before the module: a lookup by
# the bare name lists it first. `fs` is a 0-ary function of the sort, so a state
# variable; `g` takes a parameter, so it is none.
FUNCTION_STATE = """#lang ivy1.7

type pos
type byte

object decoy = {
    function append(c:byte) : byte
}

module arr(dom,rng) = {
    type this
    action append(a:this, c:rng) returns (a:this)
}

instance stream_data : arr(pos,byte)

function fs : stream_data
function g(i:pos) : stream_data

object user = {
    action by_zero_ary(c:byte) = {
        call fs.append(c)
    }
    action by_parameters(c:byte) = {
        call g.append(c)
    }
}
"""


class TestAFunctionAsAStateVariable:
    """Pins: a 0-ary function is a state variable, a function with parameters is not."""

    def test_a_zero_ary_function_reaches_its_sorts_member(self, tmp_path):
        indexer = index_files(tmp_path, {"f.ivy": FUNCTION_STATE})
        path = tmp_path / "f.ivy"
        answer = definition_of(
            indexer, path, FUNCTION_STATE, "call fs.append(c)", "append"
        )
        assert answer == row_location(indexer, path, "stream_data.append")

    def test_a_function_with_parameters_is_no_state_variable(self, tmp_path):
        indexer = index_files(tmp_path, {"f.ivy": FUNCTION_STATE})
        path = tmp_path / "f.ivy"
        answer = definition_of(
            indexer, path, FUNCTION_STATE, "call g.append(c)", "append"
        )
        # No sort is known for `g`: the word's own lookup lists the decoy's row too.
        assert answer == [
            row_location(indexer, path, "decoy.append"),
            row_location(indexer, path, "stream_data.append"),
        ]


# Members declared with a keyword the converter maps to a member kind, and state
# variables declared `parameter` and `var`; a decoy of each member name comes first.
KEYWORDS = """#lang ivy1.7

type byte

object decoy = {
    action m(c:byte)
    action n(c:byte)
    action k(c:byte)
}

object sm = {
    type this
    export action m(x:this)
    import action n(x:this)
}

object sa = {
    type this
    action k(x:this)
}

parameter pp : sa
var vv : sa

object user = {
    action by_export(v:sm) = {
        call v.m
    }
    action by_import(v:sm) = {
        call v.n
    }
    action by_parameter = {
        call pp.k
    }
    action by_var = {
        call vv.k
    }
}
"""


class TestTheKeywordsOfTheMembers:
    """Pins: a row's kind is the one the converter gives its keyword."""

    @pytest.mark.parametrize(
        "statement,member,name,keyword",
        [
            pytest.param("call v.m", "m", "sm.m", "export action", id="export_action"),
            pytest.param("call v.n", "n", "sm.n", "import action", id="import_action"),
            pytest.param("call pp.k", "k", "sa.k", "action", id="parameter_as_state"),
            pytest.param("call vv.k", "k", "sa.k", "action", id="var_as_state"),
        ],
    )
    def test_the_member_is_found(self, tmp_path, statement, member, name, keyword):
        indexer = index_files(tmp_path, {"k.ivy": KEYWORDS})
        path = tmp_path / "k.ivy"
        answer = definition_of(indexer, path, KEYWORDS, statement, member)
        ensure_deep_parsed(indexer, str(path))
        # An `export action` is read as two rows on one line, the action's and a
        # bare `export` modifier's; the member is the row of the action keyword.
        rows = [
            row
            for row in indexer.lookup_symbol(name)
            if row.symbol.decl_keyword == keyword
        ]
        assert len(rows) == 1, (name, keyword, rows)
        # The decoy's row (`decoy.m`, ...) is what the word's own lookup lists
        # first; the member's row stands alone.
        assert answer == as_locations(rows)


# `f` is a function with a parameter, of the sort `s`; `w` is typed by its call.
FUNCTION_RETURN = """#lang ivy1.7

type byte
type pos

object decoy = {
    action m(c:byte)
}

object s = {
    type this
    action m(x:this)
}

function f(i:pos) : s

object user = {
    action go(i:pos) = {
        var w := f(i);
        call w.m
    }
}
"""


class TestAReturnSortOfAFunction:
    """Pin: a local typed by a function's call has that function's range sort."""

    def test_a_local_typed_by_a_function_with_parameters_reaches_its_sorts_member(
        self, tmp_path
    ):
        indexer = index_files(tmp_path, {"f.ivy": FUNCTION_RETURN})
        path = tmp_path / "f.ivy"
        answer = definition_of(indexer, path, FUNCTION_RETURN, "call w.m", "m")
        assert answer == row_location(indexer, path, "s.m")


# `fs` is a state variable of the sort `s` in `main.ivy`, and `lib.ivy` declares
# `fs.m` as written; the sort's own member `s.m` is the decoy. (One file cannot hold
# both: the indexer keeps one row of a name there.)
EXACT_LIB = """#lang ivy1.7

object s = {
    type this
    action m(x:this)
}

object fs = {
    action m(x:s)
}
"""

EXACT_BEATS_STATE = """#lang ivy1.7

include lib

individual fs : s

object user = {
    action go = {
        call fs.m
    }
}
"""

# The exact name `frame.handle` is held by a member row, and a monitor watches it.
EXACT_NAME = """#lang ivy1.7

object frame = {
    type this
    action handle(f:this)
}

after frame.handle {
    var g : frame;
}

object user = {
    action go(f:frame) = {
        call frame.handle(f)
    }
}
"""


class TestAnExactNameWithNoReceiver:
    """Pin: a receiver-less call whose exact name a member row holds is the word's."""

    def test_definition_lists_the_words_rows_the_monitor_too(self, tmp_path):
        indexer = index_files(tmp_path, {"e.ivy": EXACT_NAME})
        path = tmp_path / "e.ivy"
        answer = definition_of(
            indexer, path, EXACT_NAME, "call frame.handle(f)", "handle"
        )
        ensure_deep_parsed(indexer, str(path))
        rows = indexer.lookup_symbol("frame.handle")
        keywords = sorted(row.symbol.decl_keyword for row in rows)
        assert keywords == ["action", "after"], keywords
        member = [row for row in rows if row.symbol.decl_keyword == "action"]
        monitor = [row for row in rows if row.symbol.decl_keyword == "after"]
        # The member's row, and the monitor's row too: the member rows alone would
        # drop the monitor.
        assert answer == as_locations(member + monitor)

    def test_the_exact_name_comes_before_a_state_variables_sort(self, tmp_path):
        files = {"lib.ivy": EXACT_LIB, "main.ivy": EXACT_BEATS_STATE}
        indexer = index_files(tmp_path, files)
        main, lib = tmp_path / "main.ivy", tmp_path / "lib.ivy"
        answer = definition_of(indexer, main, EXACT_BEATS_STATE, "call fs.m", "m")
        for each in (main, lib):
            ensure_deep_parsed(indexer, str(each))
        exact = indexer.lookup_symbol("fs.m")
        assert [row.symbol.decl_keyword for row in exact] == ["action"]
        # The exact name's row, never the sort's `s.m` (the decoy, which the state
        # variable's route would answer).
        assert answer == as_locations(exact)
        assert _row_location_in(indexer, [main, lib], "s.m", lib) not in _as_list(
            answer
        )


# A `while some` binder named as a formal, the loop followed by a call through the
# formal. `IF_SOME_TWIN` is the same text with the loop written as an `if some`, whose
# binder navigation hides too, so every row sits on the same line in both.
WHILE_SOME_LOOP = """#lang ivy1.7

object leaf = {
    type this
    action poke(x:this)
}

object rec = {
    type this
    action poke(x:this)
    action prod(x:this)
}

relation ok(X:leaf)

object user = {
    action go(x:rec) = {
        while some x:leaf. ok(x) {
            call x.poke
        };
        call x.prod
    }
}
"""

IF_SOME_TWIN = WHILE_SOME_LOOP.replace("while some", "if some", 1)


class TestAWhileSomeBindersCall:
    """Navigation at a call through a ``while some`` binder is not the formal's call.

    In the loop's body the name is the binder, whose sort is not read, so the call
    is answered as the same call through an ``if some`` binder is, never by the
    one member the formal's sort would give. Past the loop's close the name is the
    formal again.
    """

    def _answer(self, folder: Path, text: str):
        folder.mkdir()
        indexer = index_files(folder, {"binder.ivy": text})
        path = folder / "binder.ivy"
        answer = definition_of(indexer, path, text, "call x.poke", "poke")
        return indexer, path, answer

    def test_the_call_is_answered_as_an_if_some_binders_call_is(self, tmp_path):
        indexer, path, loop = self._answer(tmp_path / "loop", WHILE_SOME_LOOP)
        _, _, twin = self._answer(tmp_path / "twin", IF_SOME_TWIN)
        # Never the one row the formal's receiver would give.
        assert loop != row_location(indexer, path, "rec.poke")
        assert [each.range for each in _as_list(loop)] == [
            each.range for each in _as_list(twin)
        ]

    def test_past_the_loops_close_the_call_names_the_formals_sorts_member(
        self, tmp_path
    ):
        indexer = index_files(tmp_path, {"binder.ivy": WHILE_SOME_LOOP})
        path = tmp_path / "binder.ivy"
        answer = definition_of(indexer, path, WHILE_SOME_LOOP, "call x.prod", "prod")
        assert answer == row_location(indexer, path, "rec.prod")
