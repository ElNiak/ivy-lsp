"""Navigation through a struct field chain (engine-landing 414).

A method call's receiver written through fields (``a.b.c.poke``, ``p.payload.value(i)``)
takes one step per field, as the ``CALLS`` edges walk it
(:func:`~ivy_lsp.core.semantic.method_calls.method_members`): the step through ``f`` on
a value of sort ``S`` names ``S.f``, else ``parent(S).f``, a struct field or a
destructor of one argument, whose sort is the next ``S``. Go-to-definition and hover
follow the same walk: at a field of the chain they answer the field's row, at the
chain's member the member's row, and on the receiver the call's member, as 412's
navigation does. A member of a sort Ivy instantiates from the library
(``tp.items.append``, ``items : vector[t]``) answers the library declaration
``vector[t].append`` (413's R5), a navigation answer the model never sees. A step the
walk cannot take keeps the lookup by the word (412's fallback).

The chain tests read ``NAV_CHAINS``: ``FIELD_CHAINS``, the text of
``tests/test_calls_only_edges.py``'s field-chain section, whose ``CALLS`` edges walk
the same chains, with a decoy of each member's name declared before the modules, the
row a lookup by the word ranks first. The tests of a local read from a field read
``NAV_READS``, ``FIELD_READS`` with its decoys likewise, and those of a local read
from a state variable ``NAV_STATE_READS``, made of ``STATE_READS``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Tuple

import ivy.ivy_ast  # noqa: F401
import pytest
from lsprotocol import types as lsp

from ivy_lsp.infra.config import reset_config
from ivy_lsp.infra.utils.position_utils import word_at_position
from ivy_lsp.infra.utils.scope_ranking import FileScope, rank_label_rows
from ivy_lsp.infra.utils.symbol_resolver import ensure_deep_parsed, lookup_in_file_scope
from ivy_lsp.lsp.navigation.definition import goto_definition
from ivy_lsp.lsp.navigation.hover import format_hover_content, get_hover_info
from ivy_lsp.lsp.navigation.method_call_rows import method_call_rows
from tests.helpers.navigation_requests import (
    as_locations,
    cursor_at,
    definition_at,
    hover_text,
    index_files,
    word_rows,
)
from tests.helpers.navigation_texts import (
    FIELD_CHAINS,
    FIELD_READS,
    PAIR_READS,
    STATE_READS,
)

pytestmark = pytest.mark.unit

# A decoy of each member's name. A lookup by the word ranks a file's rows by their
# line, so the decoys come before every other declaration of the names.
CHAIN_DECOYS = """
object decoy = {
    action poke(y:byte)
    action handle(y:byte)
    action append(y:byte)
    function value(y:byte) : byte
}
"""

NAV_CHAINS = FIELD_CHAINS.replace(
    "\nmodule array(", CHAIN_DECOYS + "\nmodule array(", 1
)


def _line(text: str, after: str, declared: str) -> int:
    """Return the 0-based line of a declaration in *text*, read from the text alone.

    Args:
        text: The file's text.
        after: Text of a line before it (the object holding it).
        declared: The declaration's line, as it reads without indentation; the
            first such line after *after*'s is the one.

    Returns:
        The line's 0-based number.
    """
    lines = text.split("\n")
    start = next(i for i, each in enumerate(lines) if after in each)
    return next(i for i in range(start, len(lines)) if lines[i].strip() == declared)


def _at_name(text: str, statement: str, written: str) -> lsp.Position:
    """Return the position of the first letter of the name *written* in *statement*.

    Args:
        text: The file's text.
        statement: The statement, as its line reads without indentation.
        written: A dotted name as the statement writes it; the cursor is on its
            first part.

    Returns:
        The 0-based line of the statement and the column of the name's first letter.
    """
    lines = text.split("\n")
    line = next(i for i, each in enumerate(lines) if each.strip() == statement)
    return lsp.Position(line, lines[line].index(written))


def _row(indexer, path: Path, qualified_name: str, line: int):
    """Return the one row the indexer holds by *qualified_name*, on *line*.

    Args:
        indexer: The workspace indexer.
        path: The file holding it; parsed in full first, as a request parses it.
        qualified_name: The row's qualified name.
        line: The 0-based line the fixture text puts its declaration on.

    Returns:
        The row.
    """
    ensure_deep_parsed(indexer, str(path))
    rows = [row for row in indexer.lookup_symbol(qualified_name) or []]
    assert len(rows) == 1, (qualified_name, rows)
    assert rows[0].range[0] == line, (qualified_name, rows[0].range, line)
    return rows[0]


def _word_hover(indexer, path: Path, position: lsp.Position) -> str:
    """Return the hover of the first row the lookup by the word ranks."""
    ensure_deep_parsed(indexer, str(path))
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
    return format_hover_content(ranked[0].symbol)


@pytest.fixture
def chains(tmp_path):
    """Index ``NAV_CHAINS`` as ``chains.ivy``; give the indexer and the path."""
    return index_files(tmp_path, {"chains.ivy": NAV_CHAINS}), tmp_path / "chains.ivy"


# Each cursor on a chain: the statement, the part under the cursor, the row it answers
# (its qualified name), the line holding the object that declares it and its own line,
# and the row's signature as hover writes it.
CHAIN_PARTS = [
    pytest.param(
        "call a.b.c.poke(y)",
        "b",
        "top.b",
        "object top",
        "b : mid",
        "field b : mid",
        id="first_field",
    ),
    pytest.param(
        "call a.b.c.poke(y)",
        "c",
        "mid.c",
        "object mid",
        "c : leaf",
        "field c : leaf",
        id="second_field",
    ),
    pytest.param(
        "call a.b.c.poke(y)",
        "poke",
        "leaf.poke",
        "object leaf",
        "action poke(x:this, y:byte)",
        "action poke(x:leaf, y:byte)",
        id="chain_member",
    ),
    pytest.param(
        "call d.dleaf.poke(y)",
        "dleaf",
        "dobj.dleaf",
        "object dobj",
        "destructor dleaf(X:dobj) : leaf",
        "destructor dleaf(X:dobj) : leaf",
        id="destructor_step",
    ),
    pytest.param(
        "call d.dleaf.poke(y)",
        "poke",
        "leaf.poke",
        "object leaf",
        "action poke(x:this, y:byte)",
        "action poke(x:leaf, y:byte)",
        id="destructor_chain_member",
    ),
    pytest.param(
        "call st.p.b.c.poke(y)",
        "p",
        "st.p",
        "object st",
        "individual p : top",
        "individual p : top",
        id="state_variable_itself",
    ),
    pytest.param(
        "call st.p.b.c.poke(y)",
        "b",
        "top.b",
        "object top",
        "b : mid",
        "field b : mid",
        id="state_variables_field",
    ),
    pytest.param(
        "call st.p.b.c.poke(y)",
        "poke",
        "leaf.poke",
        "object leaf",
        "action poke(x:this, y:byte)",
        "action poke(x:leaf, y:byte)",
        id="state_variables_chain_member",
    ),
    pytest.param(
        "var f := p.payload.value(i);",
        "payload",
        "fpkt.payload",
        "object fpkt",
        "payload : frame.arr",
        "field payload : frame.arr",
        id="field_before_an_application",
    ),
    pytest.param(
        "var f := p.payload.value(i);",
        "value",
        "frame.arr.value",
        "object frame",
        "instance arr : array(idx,this)",
        "function value(a:frame.arr, i:idx) : frame",
        id="the_fields_sorts_function",
    ),
    pytest.param(
        "call f.handle(y)",
        "handle",
        "frame.handle",
        "object frame",
        "action handle(f:this, y:byte)",
        "action handle(f:frame, y:byte)",
        id="local_typed_through_the_chain",
    ),
    pytest.param(
        "var w := tp.items.append(x)",
        "items",
        "tparams.items",
        "object tparams",
        "items : vector[t]",
        "field items : vector[t]",
        id="field_of_a_bracketed_sort",
    ),
    pytest.param(
        "var w := tp.items.append(x)",
        "append",
        "vector[t].append",
        "module vector",
        "action append(a:this, v:range) returns (a:this)",
        "action append(a:vector[t], v:t) returns (a:vector[t])",
        id="bracketed_sorts_own_member",
    ),
]


class TestAFieldChain:
    """At each part of a chain, definition and hover answer that part's row.

    The cursor's part and the parts before it are the name answered: on a field,
    the field's row; on the chain's member, the member's; on the last written part
    of the state variable a receiver-less chain starts from (``p`` of ``st.p``),
    the variable's. On the first written part, a formal receiver or the state
    variable's first part (``st``), the chain's member answers, as 412's does; on a
    part in between of a longer object path (``b`` of ``a.b.p``) the word's rows
    answer, and a state variable written unqualified (``p`` inside ``st``) answers
    the member. A bracketed sort's member (``vector[t].append``) answers the
    protocol's own row when the file scope holds one, as ``NAV_CHAINS``' own
    ``autoinstance`` gives it.
    """

    @pytest.mark.parametrize(
        "statement,part,name,holder,declared,signature", CHAIN_PARTS
    )
    def test_definition_lands_on_the_parts_row(
        self, chains, statement, part, name, holder, declared, signature
    ):
        indexer, path = chains
        answer = definition_at(indexer, path, cursor_at(NAV_CHAINS, statement, part))
        row = _row(indexer, path, name, _line(NAV_CHAINS, holder, declared))
        assert answer == as_locations([row])

    @pytest.mark.parametrize(
        "statement,part,name,holder,declared,signature", CHAIN_PARTS
    )
    def test_hover_shows_the_parts_row(
        self, chains, statement, part, name, holder, declared, signature
    ):
        indexer, path = chains
        position = cursor_at(NAV_CHAINS, statement, part)
        value = hover_text(indexer, path, position.line, position.character)
        row = _row(indexer, path, name, _line(NAV_CHAINS, holder, declared))
        assert value == format_hover_content(row.symbol)
        assert f"```ivy\n{signature}\n```" in value

    def test_the_receiver_answers_the_calls_member(self, chains):
        # 412's navigation answers a call's member with the cursor on its receiver:
        # on the formal receiver of a chain, it answers the chain's member.
        indexer, path = chains
        position = _at_name(NAV_CHAINS, "call a.b.c.poke(y)", "a.b.c.poke")
        answer = definition_at(indexer, path, position)
        leaf = _line(NAV_CHAINS, "object leaf", "action poke(x:this, y:byte)")
        assert answer == as_locations([_row(indexer, path, "leaf.poke", leaf)])

    def test_hover_on_the_receiver_shows_the_calls_member(self, chains):
        indexer, path = chains
        position = _at_name(NAV_CHAINS, "call a.b.c.poke(y)", "a.b.c.poke")
        value = hover_text(indexer, path, position.line, position.character)
        leaf = _line(NAV_CHAINS, "object leaf", "action poke(x:this, y:byte)")
        row = _row(indexer, path, "leaf.poke", leaf)
        assert value == format_hover_content(row.symbol)
        assert "```ivy\naction poke(x:leaf, y:byte)\n```" in value


# A receiver-less call through a dotted state variable, with no field: `st.p` is an
# individual of the sort `top`, and a decoy `poke` comes first, the row a lookup by
# the word ranks first.
STATE_CALL = """#lang ivy1.7

type byte

object decoy = {
    action poke(y:byte)
}

object top = {
    type this
    action poke(x:this, y:byte)
}

object st = {
    individual p : top
}

object user = {
    action go(y:byte) = {
        call st.p.poke(y)
    }
}
"""


class TestAReceiverlessStateVariable:
    """At ``call st.p.poke(y)``, the variable's last part answers the variable.

    ``st.p`` is an individual of ``top`` and the call has no field. The cursor on
    the variable's last written part ``p`` answers the variable's own row, the part
    under the cursor (the controller's ruling on Task 4's review item I1, option
    (a)); 412's navigation answered the call's member there. Its earlier part
    ``st``, the object path, answers the call's member, as 412's does: a pin.
    """

    @pytest.fixture
    def state(self, tmp_path):
        """Index ``STATE_CALL`` as ``s.ivy``; give the indexer and the path."""
        return index_files(tmp_path, {"s.ivy": STATE_CALL}), tmp_path / "s.ivy"

    def test_definition_at_the_variables_last_part_lands_on_the_variable(self, state):
        indexer, path = state
        answer = definition_at(
            indexer, path, cursor_at(STATE_CALL, "call st.p.poke(y)", "p")
        )
        variable = _line(STATE_CALL, "object st", "individual p : top")
        assert answer == as_locations([_row(indexer, path, "st.p", variable)])

    def test_hover_at_the_variables_last_part_shows_the_variable(self, state):
        indexer, path = state
        position = cursor_at(STATE_CALL, "call st.p.poke(y)", "p")
        value = hover_text(indexer, path, position.line, position.character)
        variable = _line(STATE_CALL, "object st", "individual p : top")
        row = _row(indexer, path, "st.p", variable)
        assert value == format_hover_content(row.symbol)
        assert "```ivy\nindividual p : top\n```" in value

    def test_definition_at_the_object_path_lands_on_the_member(self, state):
        indexer, path = state
        position = _at_name(STATE_CALL, "call st.p.poke(y)", "st.p.poke")
        answer = definition_at(indexer, path, position)
        member = _line(STATE_CALL, "object top", "action poke(x:this, y:byte)")
        assert answer == as_locations([_row(indexer, path, "top.poke", member)])

    def test_hover_at_the_object_path_shows_the_member(self, state):
        indexer, path = state
        position = _at_name(STATE_CALL, "call st.p.poke(y)", "st.p.poke")
        value = hover_text(indexer, path, position.line, position.character)
        member = _line(STATE_CALL, "object top", "action poke(x:this, y:byte)")
        row = _row(indexer, path, "top.poke", member)
        assert value == format_hover_content(row.symbol)
        assert "```ivy\naction poke(x:top, y:byte)\n```" in value


# The same call through a longer object path: `a` and `a.b` are objects, `a.b.p` an
# individual of `top`; a decoy `poke` comes first, the row a lookup by the word ranks
# first.
LONG_PATH_CALL = """#lang ivy1.7

type byte

object decoy = {
    action poke(y:byte)
}

object top = {
    type this
    action poke(x:this, y:byte)
}

object a = {
    object b = {
        individual p : top
    }
}

object user = {
    action go(y:byte) = {
        call a.b.p.poke(y)
    }
}
"""

# The same call written unqualified inside the variable's own object: Ivy resolves
# `p.poke` to `st.p.poke`, and `p` is the only part written before the member.
UNQUALIFIED_CALL = """#lang ivy1.7

type byte

object decoy = {
    action poke(y:byte)
}

object top = {
    type this
    action poke(x:this, y:byte)
}

object st = {
    individual p : top
    action go(y:byte) = {
        call p.poke(y)
    }
}
"""


class TestAStateVariablesOtherWrittenParts:
    """The rest of the rule at a receiver-less call through a state variable.

    Written with a longer object path (``call a.b.p.poke(y)``), the cursor on a part
    in between (``b``) asks for ``a.b``, an object that holds no member, so the
    lookup by the word answers; 412's navigation answered the call's member there.
    Written unqualified inside its object (``call p.poke(y)`` in ``object st``),
    ``p`` is the first written part and answers the call's member, as 412's does: a
    pin. Each fixture's decoy ``poke`` is the row the word ranks first, so the
    member's answer and the word's differ.
    """

    @pytest.fixture
    def long_path(self, tmp_path):
        """Index ``LONG_PATH_CALL`` as ``s.ivy``; give the indexer and the path."""
        return index_files(tmp_path, {"s.ivy": LONG_PATH_CALL}), tmp_path / "s.ivy"

    @pytest.fixture
    def unqualified(self, tmp_path):
        """Index ``UNQUALIFIED_CALL`` as ``s.ivy``; give the indexer and the path."""
        return index_files(tmp_path, {"s.ivy": UNQUALIFIED_CALL}), tmp_path / "s.ivy"

    def test_definition_at_a_middle_part_lists_the_words_jump_rows(self, long_path):
        indexer, path = long_path
        member = _line(LONG_PATH_CALL, "object top", "action poke(x:this, y:byte)")
        resolved = as_locations([_row(indexer, path, "top.poke", member)])
        # The control: at the member, the call resolves to `top.poke` alone.
        at_member = cursor_at(LONG_PATH_CALL, "call a.b.p.poke(y)", "poke")
        assert definition_at(indexer, path, at_member) == resolved
        position = cursor_at(LONG_PATH_CALL, "call a.b.p.poke(y)", "b")
        answer = definition_at(indexer, path, position)
        rows = word_rows(indexer, path, position)
        assert rows, "the word's lookup lists no row"
        assert answer == as_locations(rows)
        assert len(rows) > 1, rows

    def test_hover_at_a_middle_part_shows_the_words_first_ranked_row(self, long_path):
        indexer, path = long_path
        position = cursor_at(LONG_PATH_CALL, "call a.b.p.poke(y)", "b")
        value = hover_text(indexer, path, position.line, position.character)
        assert value == _word_hover(indexer, path, position)
        # The decoy, which the lookup by the word ranks first.
        assert "```ivy\naction poke(y:byte)\n```" in value

    def test_definition_at_an_unqualified_variable_lands_on_the_member(
        self, unqualified
    ):
        indexer, path = unqualified
        position = _at_name(UNQUALIFIED_CALL, "call p.poke(y)", "p.poke")
        answer = definition_at(indexer, path, position)
        member = _line(UNQUALIFIED_CALL, "object top", "action poke(x:this, y:byte)")
        assert answer == as_locations([_row(indexer, path, "top.poke", member)])

    def test_hover_at_an_unqualified_variable_shows_the_member(self, unqualified):
        indexer, path = unqualified
        position = _at_name(UNQUALIFIED_CALL, "call p.poke(y)", "p.poke")
        value = hover_text(indexer, path, position.line, position.character)
        member = _line(UNQUALIFIED_CALL, "object top", "action poke(x:this, y:byte)")
        row = _row(indexer, path, "top.poke", member)
        assert value == format_hover_content(row.symbol)
        assert "```ivy\naction poke(x:top, y:byte)\n```" in value


class TestAFieldNamedAsTheSortsMember:
    """Pins: a two-part read of a struct field answers the field's row.

    ``var z := x.g`` with ``x:sobj``: ``sobj.g`` is a struct field, and a top-level
    action ``g`` is the member ``parent(sobj).g`` would name. As Ivy, the field stops
    the search. Task 3 put ``field`` into ``MEMBER_KINDS``, which navigation reads, so
    these were green before this task: pins, not red first. The lookup by the word
    would answer the action ``g``.
    """

    def test_definition_lands_on_the_field(self, chains):
        indexer, path = chains
        answer = definition_at(
            indexer, path, cursor_at(NAV_CHAINS, "var z := x.g", "g")
        )
        field = _row(
            indexer, path, "sobj.g", _line(NAV_CHAINS, "object sobj", "g : leaf")
        )
        assert answer == as_locations([field])
        action = _line(NAV_CHAINS, "object sobj", "action g(x:sobj, y:byte)")
        assert as_locations([_row(indexer, path, "g", action)]) != answer

    def test_hover_shows_the_field(self, chains):
        indexer, path = chains
        position = cursor_at(NAV_CHAINS, "var z := x.g", "g")
        value = hover_text(indexer, path, position.line, position.character)
        field = _row(
            indexer, path, "sobj.g", _line(NAV_CHAINS, "object sobj", "g : leaf")
        )
        assert value == format_hover_content(field.symbol)
        assert "action g(" not in value

    def test_with_no_field_of_the_name_the_parents_member_answers(self, chains):
        # The control: `call x.h(y)`, with no `sobj.h`, answers the top-level `h`.
        indexer, path = chains
        answer = definition_at(indexer, path, cursor_at(NAV_CHAINS, "call x.h(y)", "h"))
        action = _line(NAV_CHAINS, "object sobj", "action h(x:sobj, y:byte)")
        assert answer == as_locations([_row(indexer, path, "h", action)])


# A chain whose step `q` is a struct field of `holder`, its sort `leaf`; `holder` and
# `leaf` each declare `poke`, and a decoy `poke` before them is the row a lookup by
# the word ranks first.
STEP_FIELD = """#lang ivy1.7

type byte
type idx

object decoy = {
    action poke(y:byte)
}

object leaf = {
    type this
    action poke(x:this, y:byte)
}

object holder = {
    type this = struct {
        q : leaf
    }
    action poke(x:this, y:byte)
}

object user = {
    action go(h:holder, y:byte) = {
        call h.q.poke(y)
    }
}
"""

# The same chain, its step declared by no row: `holder` has a field `r` and no `q`.
UNDECLARED_STEP = STEP_FIELD.replace("        q : leaf\n", "        r : leaf\n", 1)

# The same chain, its step a row that is no field: a `q` that must be applied to an
# argument more (a destructor of two arguments).
UNKNOWN_STEPS = [
    pytest.param(
        STEP_FIELD.replace(
            "    type this = struct {\n        q : leaf\n    }\n",
            "    type this\n    destructor q(X:holder, I:idx) : leaf\n",
            1,
        ),
        id="application",
    ),
]


def _indexed_step(root: Path, text: str) -> Tuple[object, Path, lsp.Position]:
    """Index *text* as ``s.ivy`` under *root*; give the indexer, the path, the cursor.

    The cursor is on ``poke`` in ``call h.q.poke(y)``, read from *text* itself.
    """
    root.mkdir()
    return (
        index_files(root, {"s.ivy": text}),
        root / "s.ivy",
        cursor_at(text, "call h.q.poke(y)", "poke"),
    )


class TestAnUnknownStep:
    """An unknown step keeps the lookup by the word, as 412's navigation does.

    The walk ends where a step is no field (412's fallback). Each test first shows
    the same chain resolving with ``q`` declared a struct field.
    """

    @pytest.mark.parametrize("text", UNKNOWN_STEPS)
    def test_definition_lists_the_words_jump_rows(self, tmp_path, text):
        assert text != STEP_FIELD
        field, field_path, at = _indexed_step(tmp_path / "field", STEP_FIELD)
        poke = _line(STEP_FIELD, "object leaf", "action poke(x:this, y:byte)")
        resolved = as_locations([_row(field, field_path, "leaf.poke", poke)])
        # The control: with `q` a struct field, the chain's member alone.
        assert definition_at(field, field_path, at) == resolved
        indexer, path, position = _indexed_step(tmp_path / "step", text)
        answer = definition_at(indexer, path, position)
        rows = word_rows(indexer, path, position)
        assert rows, "the word's lookup lists no row"
        assert answer == as_locations(rows)
        assert len(rows) > 1, rows

    @pytest.mark.parametrize("text", UNKNOWN_STEPS)
    def test_hover_shows_the_words_first_ranked_row(self, tmp_path, text):
        field, field_path, at = _indexed_step(tmp_path / "field", STEP_FIELD)
        poke = _line(STEP_FIELD, "object leaf", "action poke(x:this, y:byte)")
        resolved = _row(field, field_path, "leaf.poke", poke)
        # The control: with `q` a struct field, the chain's member.
        assert hover_text(field, field_path, at.line, at.character) == (
            format_hover_content(resolved.symbol)
        )
        indexer, path, position = _indexed_step(tmp_path / "step", text)
        value = hover_text(indexer, path, position.line, position.character)
        assert value == _word_hover(indexer, path, position)
        # The decoy, which the lookup by the word ranks first.
        assert "```ivy\naction poke(y:byte)\n```" in value

    def test_an_application_inside_the_receiver_is_the_words(self, chains):
        # `call a.value(i).handle(y)`: the word at `handle` has no dot, so the
        # lookup by the word answers it. The control: `f.handle`, with `f` read
        # from a field's array, answers `frame.handle` alone.
        indexer, path = chains
        control = definition_at(
            indexer, path, cursor_at(NAV_CHAINS, "call f.handle(y)", "handle")
        )
        handle = _line(NAV_CHAINS, "object frame", "action handle(f:this, y:byte)")
        assert control == as_locations([_row(indexer, path, "frame.handle", handle)])
        position = cursor_at(NAV_CHAINS, "call a.value(i).handle(y)", "handle")
        answer = definition_at(indexer, path, position)
        rows = word_rows(indexer, path, position)
        assert answer == as_locations(rows)
        assert len(rows) > 1, rows


class TestAnUndeclaredStep:
    """A step no row declares answers the sort it was asked of, marked on hover.

    ``holder`` declares no ``q``: the walk knows the sort and no row of any kind
    holds the name, so the sort's own row answers, and hover says no declaration of
    the member was found. The first test shows the same chain resolving with ``q``
    declared a struct field.
    """

    def test_definition_lists_the_sorts_own_row(self, tmp_path):
        assert UNDECLARED_STEP != STEP_FIELD
        field, field_path, at = _indexed_step(tmp_path / "field", STEP_FIELD)
        poke = _line(STEP_FIELD, "object leaf", "action poke(x:this, y:byte)")
        # The control: with `q` a struct field, the chain's member alone.
        assert definition_at(field, field_path, at) == as_locations(
            [_row(field, field_path, "leaf.poke", poke)]
        )
        indexer, path, position = _indexed_step(tmp_path / "step", UNDECLARED_STEP)
        answer = definition_at(indexer, path, position)
        holder = _row(
            indexer,
            path,
            "holder",
            _line(UNDECLARED_STEP, "object leaf", "object holder = {"),
        )
        assert answer == as_locations([holder])
        # Never the word's rows, which rank the decoy first.
        rows = word_rows(indexer, path, position)
        assert len(rows) > 1, rows
        assert answer != as_locations(rows)

    def test_hover_shows_the_sort_and_says_no_declaration_was_found(self, tmp_path):
        indexer, path, position = _indexed_step(tmp_path / "step", UNDECLARED_STEP)
        value = hover_text(indexer, path, position.line, position.character)
        marker = "*Member `q` of this sort: no declaration of it was found*"
        assert marker in value
        holder = _row(
            indexer,
            path,
            "holder",
            _line(UNDECLARED_STEP, "object leaf", "object holder = {"),
        )
        assert value.replace("\n" + marker, "", 1) == format_hover_content(
            holder.symbol
        )
        assert "action poke(y:byte)" not in value


# A decoy of each member's name a call through a local read from a field names, before
# every other declaration of the names: the rows a lookup by the word ranks first.
READ_DECOYS = """
object decoy = {
    action poke(y:t)
    action append(y:t)
}
"""

NAV_READS = FIELD_READS.replace("\nmodule vector(", READ_DECOYS + "\nmodule vector(", 1)

# Each call through a local read from the field `g : leaf`, by its statement: through
# a formal, a `var p : rec` local and a state variable, and in the function form.
READ_CALLS = [
    pytest.param("call w.poke", id="formal"),
    pytest.param("call v.poke", id="typed_local"),
    pytest.param("call s.poke", id="state_variable"),
    pytest.param("call u.poke", id="function_form"),
]


@pytest.fixture
def reads(tmp_path):
    """Index ``NAV_READS`` as ``reads.ivy``; give the indexer and the path."""
    return index_files(tmp_path, {"reads.ivy": NAV_READS}), tmp_path / "reads.ivy"


class TestALocalReadFromAField:
    """At a call through a local read from a field, the field's sort's member.

    ``var w := p.g; call w.poke``, ``g : leaf``: the local takes the field's sort,
    so the method-call resolver answers ``leaf.poke``, never the lookup by the word,
    whose decoy ranks first.
    """

    @pytest.mark.parametrize("statement", READ_CALLS)
    def test_definition_lands_on_the_fields_sorts_member(self, reads, statement):
        indexer, path = reads
        answer = definition_at(indexer, path, cursor_at(NAV_READS, statement, "poke"))
        poke = _line(NAV_READS, "object leaf", "action poke(x:this)")
        assert answer == as_locations([_row(indexer, path, "leaf.poke", poke)])

    def test_a_bracketed_fields_local_gets_no_member_row(self, reads):
        """Through a local read from a ``vector[t]`` field, no member row.

        ``var z := p.items; z := z.append(x)``: the local's sort stays unknown, so
        the method-call resolver names no member. A local typed ``vector[t]``
        would have the resolver name ``vector[t].append`` and answer this file's
        row of it before any library declaration (``_instantiated_member``); no
        row here means that name was never asked for, of the file or of a library.
        The lookup by the word answers there instead; that answer is not
        asserted.
        """
        from ivy_lsp.core.parsing.reference_extraction import method_call_written_at

        indexer, path = reads
        ensure_deep_parsed(indexer, str(path))
        lines = NAV_READS.split("\n")
        scope = FileScope.of(indexer, str(path))
        at = cursor_at(NAV_READS, "z := z.append(x)", "append")
        # The call is read, through `z` read from `p.items`: an empty row list is
        # the resolver's answer, never a call the scan did not find.
        written = method_call_written_at(
            NAV_READS, str(path), indexer.get_symbols(str(path)), at.line, at.character
        )
        assert written is not None
        reference = written[0]
        assert reference.receiver is not None
        assert reference.receiver.returned_by == "p.items"
        assert method_call_rows(indexer, str(path), at, lines, scope).rows == []
        # `vector[t].append` is a row of this file, through its `autoinstance`: only
        # the refusal of the bracketed sort keeps the resolver from answering it.
        assert indexer.lookup_symbol("vector[t].append")
        # Positive control: the resolver answers `leaf.poke` through `w`, read from
        # the dotted field `g`.
        control = cursor_at(NAV_READS, "call w.poke", "poke")
        rows = method_call_rows(indexer, str(path), control, lines, scope).rows
        poke = _line(NAV_READS, "object leaf", "action poke(x:this)")
        assert as_locations(rows) == as_locations(
            [_row(indexer, path, "leaf.poke", poke)]
        )

    def test_a_two_argument_destructors_local_gets_no_member_row(self, tmp_path):
        """Through a local read with a destructor of two arguments, no member row.

        ``var w := d.dpair(i); call w.poke``: navigation reads the destructor's
        arity from its own rows, and the local stays untyped there as on both
        builds.
        """
        from ivy_lsp.core.parsing.reference_extraction import method_call_written_at

        indexer = index_files(tmp_path, {"pairs.ivy": PAIR_READS})
        path = tmp_path / "pairs.ivy"
        ensure_deep_parsed(indexer, str(path))
        lines = PAIR_READS.split("\n")
        scope = FileScope.of(indexer, str(path))
        at = cursor_at(PAIR_READS, "call w.poke", "poke")
        written = method_call_written_at(
            PAIR_READS, str(path), indexer.get_symbols(str(path)), at.line, at.character
        )
        assert written is not None
        reference = written[0]
        assert reference.receiver is not None
        assert reference.receiver.returned_by == "d.dpair"
        assert method_call_rows(indexer, str(path), at, lines, scope).rows == []
        # Positive control: the one-argument `dleaf` of the same sort types `v`.
        control = cursor_at(PAIR_READS, "call v.poke", "poke")
        rows = method_call_rows(indexer, str(path), control, lines, scope).rows
        poke = _line(PAIR_READS, "object leaf", "action poke(x:this)")
        assert as_locations(rows) == as_locations(
            [_row(indexer, path, "leaf.poke", poke)]
        )


# A decoy of each member's name a call through a local read from a state variable
# names, before every other declaration of the names: the rows a lookup by the word
# ranks first.
STATE_READ_DECOYS = """
object decoy = {
    action poke(y:t)
    action append(y:t)
}
"""

NAV_STATE_READS = STATE_READS.replace(
    "\nmodule vector(", STATE_READ_DECOYS + "\nmodule vector(", 1
)

# Each call through a local read from a state variable of sort `leaf`, by its
# statement: the name itself in each of its forms, then the name read through a value.
STATE_READ_CALLS = [
    pytest.param("call qv.poke", id="individual"),
    pytest.param("call qw.poke", id="var"),
    pytest.param("call qp.poke", id="parameter"),
    pytest.param("call qo.poke", id="inside_an_object_read_from_outside"),
    pytest.param("call qi.poke", id="inside_an_object_read_from_inside"),
    pytest.param("call qt.poke", id="applied_to_its_argument"),
    pytest.param("call qc.poke", id="a_module_copys_individual"),
    pytest.param("call qk.poke", id="a_module_copys_nullary_function"),
    pytest.param("call wp.poke", id="through_a_value_the_parents_member"),
    pytest.param("call wo.poke", id="through_a_value_the_sorts_own_member"),
    pytest.param("call wk.poke", id="through_a_value_applied_to_it"),
    pytest.param("call ws.poke", id="a_state_variables_member"),
]


@pytest.fixture
def state_reads(tmp_path):
    """Index ``NAV_STATE_READS`` as ``states.ivy``; give the indexer and the path."""
    return (
        index_files(tmp_path, {"states.ivy": NAV_STATE_READS}),
        tmp_path / "states.ivy",
    )


class TestALocalReadFromAStateVariable:
    """At a call through a local read from a state variable, its sort's member.

    ``var qv := sv; call qv.poke``, ``individual sv : leaf``: the local takes the
    variable's sort, so the method-call resolver answers ``leaf.poke``, never the
    lookup by the word, whose decoy ranks first.
    """

    @pytest.mark.parametrize("statement", STATE_READ_CALLS)
    def test_definition_lands_on_the_variables_sorts_member(
        self, state_reads, statement
    ):
        indexer, path = state_reads
        answer = definition_at(
            indexer, path, cursor_at(NAV_STATE_READS, statement, "poke")
        )
        poke = _line(NAV_STATE_READS, "object leaf", "action poke(x:this)")
        assert answer == as_locations([_row(indexer, path, "leaf.poke", poke)])

    @pytest.mark.parametrize("statement", STATE_READ_CALLS)
    def test_hover_shows_the_variables_sorts_member(self, state_reads, statement):
        indexer, path = state_reads
        position = cursor_at(NAV_STATE_READS, statement, "poke")
        value = hover_text(indexer, path, position.line, position.character)
        poke = _line(NAV_STATE_READS, "object leaf", "action poke(x:this)")
        row = _row(indexer, path, "leaf.poke", poke)
        assert value == format_hover_content(row.symbol)

    def test_a_local_read_through_the_first_gets_no_member_row(self, state_reads):
        """Through a local read from another inferred local, no member row.

        ``var ta := sr; var tb := ta.g; call tb.poke``: ``tb``'s right side reads
        through ``ta``, itself inferred, so ``tb`` has no receiver and the scan
        reads no method call there; ``ta``, one step from the variable, answers
        ``rec.poke``.
        """
        indexer, path = state_reads
        ensure_deep_parsed(indexer, str(path))
        lines = NAV_STATE_READS.split("\n")
        scope = FileScope.of(indexer, str(path))
        at = cursor_at(NAV_STATE_READS, "call tb.poke", "poke")
        assert method_call_rows(indexer, str(path), at, lines, scope).rows == []
        # Positive control: `ta`, read from the variable `sr` of sort `rec`.
        control = cursor_at(NAV_STATE_READS, "call ta.poke;", "poke")
        rows = method_call_rows(indexer, str(path), control, lines, scope).rows
        poke = _line(NAV_STATE_READS, "object rec", "action poke(x:this)")
        assert as_locations(rows) == as_locations(
            [_row(indexer, path, "rec.poke", poke)]
        )

    def test_a_bracketed_variables_local_gets_no_member_row(self, state_reads):
        """Through a local read from a ``vector[t]`` variable, no member row.

        ``var z := bag; z := z.append(x)``: the local's sort stays unknown, so the
        method-call resolver names no member. A local typed ``vector[t]`` would
        have the resolver name ``vector[t].append`` and answer this file's row of
        it before any library declaration (``_instantiated_member``); no row here
        means that name was never asked for, of the file or of a library. The
        lookup by the word answers there instead; that answer is not asserted.
        """
        from ivy_lsp.core.parsing.reference_extraction import method_call_written_at

        indexer, path = state_reads
        ensure_deep_parsed(indexer, str(path))
        lines = NAV_STATE_READS.split("\n")
        scope = FileScope.of(indexer, str(path))
        at = cursor_at(NAV_STATE_READS, "z := z.append(x)", "append")
        # The call is read, through `z` read from `bag`: an empty row list is the
        # resolver's answer, never a call the scan did not find.
        written = method_call_written_at(
            NAV_STATE_READS,
            str(path),
            indexer.get_symbols(str(path)),
            at.line,
            at.character,
        )
        assert written is not None
        reference = written[0]
        assert reference.receiver is not None
        assert reference.receiver.returned_by == "bag"
        assert method_call_rows(indexer, str(path), at, lines, scope).rows == []
        # `vector[t].append` is a row of this file, through its `autoinstance`: only
        # the refusal of the bracketed sort keeps the resolver from answering it.
        assert indexer.lookup_symbol("vector[t].append")
        # Positive control: the resolver answers `leaf.poke` through `qv`, read
        # from the variable `sv` of the dotted sort `leaf`.
        control = cursor_at(NAV_STATE_READS, "call qv.poke", "poke")
        rows = method_call_rows(indexer, str(path), control, lines, scope).rows
        poke = _line(NAV_STATE_READS, "object leaf", "action poke(x:this)")
        assert as_locations(rows) == as_locations(
            [_row(indexer, path, "leaf.poke", poke)]
        )


# --- A member of a sort the library instantiates (413's R5) ---------------------

# A struct field of sort vector[t], so Ivy places the expansion in collections.ivy, and
# one of vector[u], whose `append` sits on the same library line. A decoy `append`
# in the file is what the lookup by the word lists.
_LIBRARY_USE = (
    "include p_types\n"
    "object decoy = {\n"
    "    action append(x:t)\n"
    "}\n"
    "object tparams = {\n"
    "    type this = struct {\n"
    "        items : vector[t],\n"
    "        others : vector[u]\n"
    "    }\n"
    "}\n"
    "object user = {\n"
    "    action by_vector(tp:tparams, x:t) = {\n"
    "        var w := tp.items.append(x)\n"
    "    }\n"
    "}\n"
)
_CALL = "var w := tp.items.append(x)"


@pytest.fixture
def _fresh_config():
    reset_config()
    yield
    reset_config()


@pytest.fixture
def library_built(tmp_path, monkeypatch, _fresh_config):
    """A protocol using vector[t] through a struct field, its stored index built.

    Gives the root and the using file's path.
    """
    from tests.helpers.library_index import (
        VECTOR_USERS,
        build_library_index,
        library_workspace,
        p_folder,
    )

    files: Dict[str, str] = {
        "protocol-testing/p/p_types.ivy": VECTOR_USERS[
            "protocol-testing/p/p_types.ivy"
        ],
        "protocol-testing/p/p_use.ivy": _LIBRARY_USE,
    }
    root = library_workspace(tmp_path, monkeypatch, files)
    build_library_index(root)
    return root, p_folder(root) / "p_use.ivy"


def _library_ask(path: Path, part: str) -> Tuple[str, lsp.Position, List[str]]:
    lines = path.read_text().split("\n")
    line = next(i for i, each in enumerate(lines) if each.strip() == _CALL)
    return str(path), lsp.Position(line, lines[line].index("." + part) + 1), lines


def _where(location: lsp.Location) -> Tuple[str, int]:
    return os.path.basename(location.uri), location.range.start.line


def _all(answer) -> List[lsp.Location]:
    if answer is None:
        return []
    return answer if isinstance(answer, list) else [answer]


class TestALibraryMember:
    """At ``tp.items.append`` (``items : vector[t]``), the library's member.

    The answer is ``vector[t].append``. The walk reaches the sort ``vector[t]``,
    which Ivy instantiates in ``collections.ivy``; the member's full name is read
    from the library's stored rows, at Ivy's ``instantiate array`` line, by the
    library's own lookup. The lookup by the word would list the decoy.
    """

    def test_definition_lands_on_the_library_row(self, library_built):
        from ivy_lsp.lsp.navigation.library_lookup import LibraryLookup
        from tests.helpers.library_index import (
            APPEND_LINE,
            library_context,
            stored_indexer,
        )

        root, use = library_built
        filepath, position, lines = _library_ask(use, "append")
        answer = goto_definition(
            stored_indexer(root),
            filepath,
            position,
            lines,
            library=LibraryLookup(library_context(root)),
        )
        assert [_where(each) for each in _all(answer)] == [
            ("collections.ivy", APPEND_LINE)
        ]

    def test_hover_shows_the_library_row(self, library_built):
        from ivy_lsp.lsp.navigation.library_lookup import LibraryLookup
        from tests.helpers.library_index import library_context, stored_indexer

        root, use = library_built
        filepath, position, lines = _library_ask(use, "append")
        library = LibraryLookup(library_context(root))
        hover = get_hover_info(
            stored_indexer(root), filepath, position, lines, library=library
        )
        assert hover is not None
        found = library.find("vector[t].append", filepath)
        assert len(found) == 1, found
        assert hover.contents.value == (
            format_hover_content(found[0].symbol)
            + "\n\n*Library declaration* in `collections.ivy`"
        )
        assert "append(a:vector[t].t, v:t)" in hover.contents.value
        assert "vector[u]" not in hover.contents.value

    def test_the_field_itself_lands_on_its_row(self, library_built):
        from ivy_lsp.lsp.navigation.library_lookup import LibraryLookup
        from tests.helpers.library_index import library_context, stored_indexer

        root, use = library_built
        filepath, position, lines = _library_ask(use, "items")
        answer = goto_definition(
            stored_indexer(root),
            filepath,
            position,
            lines,
            library=LibraryLookup(library_context(root)),
        )
        line = lines.index("        items : vector[t],")
        assert [_where(each) for each in _all(answer)] == [("p_use.ivy", line)]

    def test_the_library_lookup_reads_a_members_name_whole(self, library_built):
        from ivy_lsp.lsp.navigation.library_lookup import LibraryLookup
        from tests.helpers.library_index import APPEND_LINE, library_context

        root, use = library_built
        library = LibraryLookup(library_context(root))
        whole = library.find("vector[t].append", str(use), suffixes=False)
        assert [(os.path.basename(s.filepath), s.range[0]) for s in whole] == [
            ("collections.ivy", APPEND_LINE)
        ]
        # A sort no file instantiates: the word's reading falls back to `append`,
        # the whole name's reading finds nothing.
        assert library.find("vector[zz].append", str(use))
        assert library.find("vector[zz].append", str(use), suffixes=False) == []
