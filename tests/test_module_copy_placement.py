"""A module copy's rows sit on the copy's ``instance`` line (engine-landing 416).

Ivy gives every declaration of a module copy (``instance tdata : arr(pos,byte)``) the
location of its ``instance`` line, with a ``reference`` to the module's body; a
nested copy (a module that itself instantiates a module) carries the outermost
``instance`` line of the file, and a copy of an included file's module carries this
file's ``instance`` line with a reference into the included file. The parser path
places each such declaration's rows on that line, as the library path already did,
and a call made in a copy's body carries that line as its ``source_line``, so the
call's ``CALLS`` edge leaves the copy's node there. The outline lists each copy's
members on its ``instance`` line.

Every expected line is the number of a line of the fixture's text, never a row's or
a node's: an expectation read from a row moves with the row.

Two guards come with the move. On the stored build, a copy's rows own no ``{ ... }``
written after the copy's line that no row owns, so the regex path reads no call
inside it. In a file holding a ``...`` continuation, a copy's declarations that Ivy
locates at the ``instance`` line keep Ivy's names, so a copy written beside the
continuation keeps its ``CALLS`` edges on both builds, and so does one written
inside it, by ``instance`` or ``instantiate``, whose rows Tier 1 gives the
continuation's name, dotted, at the file's top level; a name written in its module
resolves through the continuation's body as through an object's
(``TestACopyInsideAContinuation``, ``TestACopyAndTheObjectsAroundIt``). The action
Ivy makes of a copy's monitor body has no location of its own and is read as any
monitor body is.

A ``...`` continuation written in a module's body (``object y = { ...``) is read in
each copy as Ivy's parser reads it (``TestAContinuationInAModulesBody``): with no
``y`` the module's level declares plainly, Ivy names its members ``y.<name>``, under
neither the copy's name nor an object's around it, and Tier 1 gives them dotted rows
on the copy's line, the copy's own ``instance`` row then often having no children;
a name written in the continuation is its member only when its own body declares it
or a plain declaration of ``y`` read before it at its level does (with the
continuations of ``y`` between them), never when a later body declares it. Where
the text does not decide those members, the stored build gives the continuation no
edge: a missing edge, never a wrong one.

A dotted copy written in a module's body (``instance w.d : inner(rng)``) is read in
each copy of the module under the object its name resolves to there
(``TestADottedCopyInAModulesBody``). Where the copy's own rows hold no row of the
name as written, Tier 1 gives the dotted copy's members as children of a row of the
qualified name it resolves to, beside that object's other members: its actions on
the copy's line, an object merged under an existing row of its name, which may sit
on another line. The stored build reads the dotted copy's bodies from the children
on its line whose names its module declares at its own level, and each scope nested
in it from the children its own body declares; a name written in it resolves
through those declared names wherever their rows sit. It gives no edge where those
names are undecided or where two rows of one action disagree in their formals: a
missing edge, never a wrong one.

A plain ``object y = {`` or ``isolate y = {`` written in a module's body is read in
each copy by the names its own body declares (``TestAPlainObjectInAModulesBody``):
Ivy hands a plain body the dictionary of those names alone, so a name another body
gives the object (a ``...`` continuation, at its level or anywhere else) is no member
there, though Tier 1 files it under the copy's ``y`` row. Where the text does not
decide the body's own names and a continuation of ``y`` is declared at its level, the
stored build gives the body no edge: a missing edge, never a wrong one. An undecided
body with no continuation of ``y`` declared at its level is read from its row's
children: where ``y`` is continued elsewhere, a call in it to a name only that
continuation declares is the continuation's member's on the stored build alone.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterator, List, Set, Tuple

import ivy.ivy_ast  # noqa: F401
import pytest

from ivy_lsp.core.parsing.ast_to_symbols import (
    ast_to_symbols,
    extract_references_from_ast,
)
from ivy_lsp.core.parsing.parser_session import IvyParserWrapper
from ivy_lsp.core.parsing.reference_extraction import (
    extract_copy_references,
    extract_references_regex,
)
from ivy_lsp.core.semantic.edges import SemanticEdgeType
from ivy_lsp.core.semantic.nodes import SymbolNode
from ivy_lsp.infra.utils.position_utils import make_range
from ivy_lsp.infra.utils.symbol_resolver import ensure_deep_parsed
from ivy_lsp.lsp.document_symbols import compute_document_symbols
from tests.helpers.call_edges import (
    Edge,
    build_live,
    build_stored,
    calls_of,
    write_texts,
)
from tests.helpers.module_copies import extracted_files
from tests.helpers.navigation_requests import definition_of, index_files, row_location
from tests.helpers.navigation_texts import NAV_METHODS

pytestmark = pytest.mark.unit


@pytest.fixture
def build(edge_build):
    """The stored build in one run of a test, the live build in the other."""
    return edge_build


# A module ``incmod`` of an included file, copied by ``im`` in ``MAIN``.
INC = """#lang ivy1.7

module incmod(d) = {
    action handle(x:d)
    action other(x:d)
}
"""

# A same-file module ``arr`` with each declaration kind, a body that calls a member,
# and an ``after`` monitor; two copies of it; a nested copy through ``outer``; a copy
# of the included ``incmod``; an action of the file's own calling a copy's action;
# and a decoy object whose ``action append`` and ``action handle`` come before every
# module, the first ``action <leaf>`` lines of the text.
MAIN = """#lang ivy1.7

include inc

type pos
type byte

object decoy = {
    action append(c:byte)
    action handle
}

module arr(dom,rng) = {
    type this
    action append(a:this, c:rng) returns (a:this)
    function value(a:this, i:dom) : rng
    relation full(a:this)
    individual zero : this
    action push(a:this, c:rng) returns (a:this) = {
        a := a.append(c)
    }
    after append {
        require true
    }
}

module outer(d) = {
    instance inner : arr(d,byte)
    action go(c:byte) = {
        var x : inner;
        x := x.append(c)
    }
}

instance stream_data : arr(pos,byte)
instance tdata : arr(pos,byte)
instance nest : outer(pos)
instance im : incmod(pos)

action own_written(c:byte) = {
    var s : stream_data;
    s := s.push(c)
}
"""

FILES = {"m.ivy": MAIN, "inc.ivy": INC}
SCOPES = {"m.ivy": {"m.ivy", "inc.ivy"}}


def _line(start: str, source: str = MAIN) -> int:
    """Return the 0-based number of the one line of *source* that starts with *start*.

    Args:
        start: The line's opening text, its indentation included.
        source: The fixture's text, ``MAIN`` unless given.

    Returns:
        The line's 0-based number.
    """
    found = [i for i, text in enumerate(source.split("\n")) if text.startswith(start)]
    assert len(found) == 1, (start, found)
    return found[0]


# Each copy's action, with the opening of the ``instance`` line Ivy places it on: a
# nested copy's is the outermost one, ``instance nest``.
COPY_ACTIONS = [
    pytest.param("stream_data.append", "instance stream_data :", id="append"),
    pytest.param("tdata.append", "instance tdata :", id="second_copy_append"),
    pytest.param("stream_data.push", "instance stream_data :", id="push"),
    pytest.param("tdata.push", "instance tdata :", id="second_copy_push"),
    pytest.param("nest.inner.append", "instance nest :", id="nested_append"),
    pytest.param("nest.inner.push", "instance nest :", id="nested_push"),
    pytest.param("nest.go", "instance nest :", id="outer_modules_own"),
    pytest.param("im.handle", "instance im :", id="included_module_decoyed"),
]

# Each copy's action whose body makes a call, with its ``instance`` line's opening.
COPY_CALLERS = [
    pytest.param("stream_data.push", "instance stream_data :", id="push"),
    pytest.param("tdata.push", "instance tdata :", id="second_copy_push"),
    pytest.param("nest.inner.push", "instance nest :", id="nested_push"),
    pytest.param("nest.go", "instance nest :", id="outer_modules_own"),
]


def _write_fixture(tmp_path: Path) -> Path:
    """Write ``MAIN`` and ``INC`` to *tmp_path*; return the main file's path."""
    write_texts(tmp_path, FILES)
    return tmp_path / "m.ivy"


@pytest.fixture
def parsed(tmp_path):
    """Parse ``MAIN`` by its path, its include read from its directory."""
    path = _write_fixture(tmp_path)
    result = IvyParserWrapper().parse(MAIN, filename=str(path))
    assert result.success, result.errors
    return result.ast, str(path)


def _rows(symbols, prefix: str = "") -> Iterator[Tuple[str, object]]:
    """Yield ``(qualified name, row)`` for every row, children included."""
    for sym in symbols:
        qualified = f"{prefix}.{sym.name}" if prefix else sym.name
        yield qualified, sym
        yield from _rows(sym.children, qualified)


def _named(parsed, name: str) -> List[object]:
    """Return the rows ``ast_to_symbols`` gives *name*, in the outline's order."""
    ast, path = parsed
    return [
        row
        for qualified, row in _rows(ast_to_symbols(ast, path, MAIN))
        if qualified == name
    ]


def _action_lines(parsed, name: str) -> List[int]:
    """Return the 0-based lines of *name*'s rows stored with the keyword ``action``."""
    return [
        row.range[0] for row in _named(parsed, name) if row.decl_keyword == "action"
    ]


class TestTheFixture:
    def test_the_decoys_come_before_every_module_and_the_include_is_read(self, parsed):
        assert _line("object decoy") < _line("module arr(") < _line("module outer(")
        # The included module's copy holds both members: the include was read.
        assert _action_lines(parsed, "im.other") and _action_lines(parsed, "im.handle")


class TestTheRowsOfACopy:
    """``ast_to_symbols`` places each copy's rows on its ``instance`` line."""

    @pytest.mark.parametrize("name,instance", COPY_ACTIONS)
    def test_a_copys_action_row_sits_on_its_instance_line(self, parsed, name, instance):
        assert _action_lines(parsed, name) == [_line(instance)]

    @pytest.mark.parametrize(
        "name,start",
        [
            pytest.param(
                "decoy.append", "    action append(c:byte)", id="decoy_append"
            ),
            pytest.param("decoy.handle", "    action handle", id="decoy_handle"),
            pytest.param("own_written", "action own_written(", id="files_own"),
        ],
    )
    def test_a_declaration_written_in_the_file_keeps_its_line(
        self, parsed, name, start
    ):
        # Pins: no ``reference``, so the row stays on the line it is written on.
        assert _action_lines(parsed, name) == [_line(start)]

    @pytest.mark.parametrize(
        "name,keyword,instance",
        [
            pytest.param(
                "stream_data.value", "function", "instance stream_data :", id="function"
            ),
            pytest.param(
                "stream_data.full", "relation", "instance stream_data :", id="relation"
            ),
            pytest.param(
                "stream_data.zero",
                "individual",
                "instance stream_data :",
                id="individual",
            ),
            pytest.param(
                "im.other", "action", "instance im :", id="included_module_undecoyed"
            ),
        ],
    )
    def test_a_copys_row_already_on_its_instance_line_stays(
        self, parsed, name, keyword, instance
    ):
        # Pins: these rows sat on the ``instance`` line before 416.
        rows = _named(parsed, name)
        assert [(row.decl_keyword, row.range[0]) for row in rows] == [
            (keyword, _line(instance))
        ]

    @pytest.mark.parametrize(
        "prefix,instance",
        [
            pytest.param("stream_data", "instance stream_data :", id="copy"),
            pytest.param("tdata", "instance tdata :", id="second_copy"),
            pytest.param("nest.inner", "instance nest :", id="nested_copy"),
        ],
    )
    def test_a_copys_monitor_rows_stay_on_its_instance_line(
        self, parsed, prefix, instance
    ):
        # Pin: the ``after append`` row (the MixinDecl's) and the action Ivy makes of
        # its body (``append[afterN]``) sat on the ``instance`` line before 416.
        ast, path = parsed
        monitors = [
            row
            for qualified, row in _rows(ast_to_symbols(ast, path, MAIN))
            if qualified.startswith(prefix + ".append") and row.decl_keyword == "after"
        ]
        assert len(monitors) == 2, monitors
        assert {row.range[0] for row in monitors} == {_line(instance)}

    @pytest.mark.parametrize("name,instance", COPY_ACTIONS)
    def test_a_copys_action_row_keeps_the_keyword_action(self, parsed, name, instance):
        # Pin: the row moves, its keyword stays; an ``append`` also holds its monitor's
        # ``after`` row.
        keywords = sorted(row.decl_keyword for row in _named(parsed, name))
        expected = ["action", "after"] if name.endswith(".append") else ["action"]
        assert keywords == expected


class TestTheReferencesOfACopy:
    """A call in a copy's body has the copy's ``instance`` line as ``source_line``."""

    @pytest.mark.parametrize("name,instance", COPY_CALLERS)
    def test_a_copys_call_has_its_instance_line_as_source_line(
        self, parsed, name, instance
    ):
        ast, path = parsed
        refs = [
            r
            for r in extract_references_from_ast(ast, path, MAIN)
            if r.source_name == name
        ]
        # Both lines are 0-based, as stored; Ivy locates the call on the
        # ``instance`` line too.
        assert [(r.source_line, r.line) for r in refs] == [
            (_line(instance), _line(instance))
        ]
        # The same line as the copy's row: one placement rule for both.
        assert [r.source_line for r in refs] == _action_lines(parsed, name)

    def test_a_call_of_the_files_own_action_is_unchanged(self, parsed):
        # Pin: no ``reference``, so its row's line and the call's own line.
        ast, path = parsed
        refs = [
            r
            for r in extract_references_from_ast(ast, path, MAIN)
            if r.source_name == "own_written"
        ]
        assert [(r.target_name, r.source_line, r.line) for r in refs] == [
            ("s.push", _line("action own_written("), _line("    s := s.push(c)"))
        ]


def _calling_lines(model, name: str) -> List[int]:
    """Return the 1-based lines of *name*'s ``m.ivy`` nodes a CALLS edge leaves."""
    return sorted(
        node.line
        for node in model.get_nodes_by_type(SymbolNode)
        if node.qualified_name == name
        and os.path.basename(node.file) == "m.ivy"
        and any(
            etype == SemanticEdgeType.CALLS for etype, _ in model.get_outgoing(node.id)
        )
    )


class TestTheEdgesOfACopy:
    """Each copy's ``CALLS`` edge leaves its node on the copy's ``instance`` line."""

    @pytest.mark.parametrize("name,instance", COPY_CALLERS)
    def test_a_copys_calls_edge_leaves_its_node_on_the_instance_line(
        self, build, tmp_path, name, instance
    ):
        model = build(write_texts(tmp_path, FILES), SCOPES)
        # A node's line is 1-based.
        assert _calling_lines(model, name) == [_line(instance) + 1]

    def test_both_builds_give_the_same_calls(self, tmp_path):
        # Pin: the regex path (stored rows) and the parser path agree on the fixture,
        # and each copy caller's edge is among them, so the equality is not two
        # empty sets.
        root = write_texts(tmp_path, FILES)
        live = calls_of(build_live(root, SCOPES))
        assert live == calls_of(build_stored(root, SCOPES))
        callers = {param.values[0] for param in COPY_CALLERS}
        assert {
            (source, target) for (source, _), (target, _) in live if source in callers
        } == {
            # ``a := a.append(c)``: the formal's sort is the copy, so its ``append``.
            ("stream_data.push", "stream_data.append"),
            ("tdata.push", "tdata.append"),
            ("nest.inner.push", "nest.inner.append"),
            # ``x := x.append(c)``, ``var x : inner``: ``inner`` is the copy's own.
            ("nest.go", "nest.inner.append"),
        }


class TestTheOutline:
    """The outline lists each copy's ``append`` on the copy's ``instance`` line."""

    @pytest.mark.parametrize(
        "copy,instance",
        [
            pytest.param("stream_data", "instance stream_data :", id="copy"),
            pytest.param("tdata", "instance tdata :", id="second_copy"),
        ],
    )
    def test_a_copys_append_is_listed_on_its_instance_line(
        self, tmp_path, copy, instance
    ):
        path = _write_fixture(tmp_path)
        outline = compute_document_symbols(IvyParserWrapper(), None, MAIN, str(path))
        entries = [entry for entry in outline if entry.name == copy and entry.children]
        assert len(entries) == 1, [(e.name, e.kind) for e in outline]
        # The action's entry and its ``after`` monitor's, both named ``append``.
        lines = [c.range.start.line for c in entries[0].children if c.name == "append"]
        assert lines == [_line(instance)] * 2


# 412's ``NAV_METHODS`` with its ``append`` decoy written as an action, the form 412
# could not hold (its D6): an ``action append`` before the modules was the line the
# engine placed each copy's ``append`` row on. 412's fixture keeps the function decoy,
# whose signature its hover pins read.
FUNCTION_DECOY = "    function append(c:byte) : byte"
ACTION_DECOY = "    action append(c:byte)"
NAV_ACTION_DECOY = NAV_METHODS.replace(FUNCTION_DECOY, ACTION_DECOY, 1)


class TestAnActionDecoyBeforeTheModules:
    """A copy's method call answers the copy's row, never the decoy's line."""

    @pytest.fixture
    def indexed(self, tmp_path):
        indexer = index_files(tmp_path, {"methods.ivy": NAV_ACTION_DECOY})
        return indexer, tmp_path / "methods.ivy"

    def test_the_decoy_is_an_action_on_its_own_line(self, indexed):
        assert NAV_ACTION_DECOY.count(ACTION_DECOY) == 1
        indexer, path = indexed
        ensure_deep_parsed(indexer, str(path))
        rows = indexer.lookup_symbol("decoy.append")
        line = NAV_ACTION_DECOY.split("\n").index(ACTION_DECOY)
        assert [(row.symbol.decl_keyword, row.range[0]) for row in rows] == [
            ("action", line)
        ]

    @pytest.mark.parametrize(
        "statement,name,instance",
        [
            pytest.param(
                "r := s.append(c)",
                "stream_data.append",
                "instance stream_data : arr(pos,byte)",
                id="copy",
            ),
            pytest.param(
                "x := x.append(c)",
                "tdata.append",
                "instance tdata : arr_t(pos,byte)",
                id="named_sort_copy",
            ),
        ],
    )
    def test_a_method_call_answers_the_copys_row_on_its_instance_line(
        self, indexed, statement, name, instance
    ):
        indexer, path = indexed
        answer = definition_of(indexer, path, NAV_ACTION_DECOY, statement, "append")
        line = NAV_ACTION_DECOY.split("\n").index(instance)
        assert answer == row_location(indexer, path, name)
        assert answer.range == make_range(line, 0, line, len(instance))


# A same-file module ``arr``, then an ``export action append`` written between the
# module's body and the copy's ``instance`` line, so the nearest ``action append``
# keyword above that line is the export's, not the module's. A copy's action carries
# Ivy's ``reference``, so no keyword of the file is its own and its row keeps the
# keyword ``action``; read from the ``instance`` line upward, it would take the
# export's. Written before the module, the decoy would not be the nearest keyword,
# and the module's own ``action append`` would give ``action`` either way.
EXPORT_DECOY = """#lang ivy1.7

type pos
type byte

action target(c:byte) = {}

module arr(dom,rng) = {
    action append(c:rng) = {
        call target(c)
    }
}

export action append(c:byte) = {}

instance tdata : arr(pos,byte)
"""


class TestAnExportedDecoyAboveACopy:
    """A copy's action row keeps ``action`` below a nearer ``export action``."""

    @pytest.fixture
    def decoyed(self, tmp_path):
        path = tmp_path / "m.ivy"
        path.write_text(EXPORT_DECOY)
        result = IvyParserWrapper().parse(EXPORT_DECOY, filename=str(path))
        assert result.success, result.errors
        return list(_rows(ast_to_symbols(result.ast, str(path), EXPORT_DECOY)))

    def test_the_export_is_the_nearest_append_above_the_copy(self, decoyed):
        # Pin of the shape: the export sits between the module's ``action append``
        # and the copy's line, and its own row is stored ``export action``.
        export = _line("export action append(", EXPORT_DECOY)
        module_append = _line("    action append(", EXPORT_DECOY)
        assert module_append < export < _line("instance tdata :", EXPORT_DECOY)
        assert ("export action", export) in [
            (row.decl_keyword, row.range[0])
            for qualified, row in decoyed
            if qualified == "append"
        ]

    def test_the_copys_action_row_keeps_the_keyword_action(self, decoyed):
        assert [
            row.decl_keyword
            for qualified, row in decoyed
            if qualified == "tdata.append"
        ] == ["action"]


# A same-file module with no monitor (a copy's ``after`` row sat on its line before
# 416 too), then a copy whose line is followed by a ``{ ... }`` that no row owns: a
# ``proof`` block, which Ivy's parser makes a ``ProofDecl`` and the parser path gives
# no row. Its ``apply other`` names an action no copy calls, so a body taken from
# that brace would show as a reference and an edge of its own.
ROWLESS_HEAD = """#lang ivy1.7

type pos
type byte

action target(c:byte) = {}
action other(c:byte) = {}

module arr(dom,rng) = {
    action push(c:rng) = {
        call target(c)
    }
}

property [lemma] true

"""
PROOF = """proof [lemma] {
    apply other
}
"""
AFTER_INSTANCE = (
    ROWLESS_HEAD
    + "instance tdata : arr(pos,byte)\n"
    + PROOF
    + "\naction own_written(c:byte) = {\n    call tdata.push(c)\n}\n"
)
AFTER_INSTANTIATE = (
    ROWLESS_HEAD
    + "object z = {\n    instantiate arr(pos,byte)\n}\n"
    + PROOF
    + "\naction own_written(c:byte) = {\n    call z.push(c)\n}\n"
)
# The ``instance`` form with the module's ``push`` monitored by an ``after``. Ivy
# locates the monitor's own ``after`` row on the copy's ``instance`` line, and the
# engine anchors there the action Ivy makes of its body, which has no location; both
# sat there before 416 too, so a monitor row is there to take the brace even on the
# base engine.
PUSH = "    action push(c:rng) = {\n        call target(c)\n    }\n"
MONITORED_PUSH = PUSH + "    after push {\n        call target(c)\n    }\n"
AFTER_A_MONITORED_INSTANCE = AFTER_INSTANCE.replace(PUSH, MONITORED_PUSH, 1)
ROWLESS = [
    pytest.param(AFTER_INSTANCE, "tdata.push", "instance tdata :", id="instance"),
    pytest.param(AFTER_INSTANTIATE, "z.push", "    instantiate arr(", id="instantiate"),
    pytest.param(
        AFTER_A_MONITORED_INSTANCE,
        "tdata.push",
        "instance tdata :",
        id="instance_monitored",
    ),
]


def _proof_lines(source: str) -> range:
    """Return the 0-based lines of *source*'s ``proof`` block, its braces' included."""
    start = _line("proof [lemma] {", source)
    return range(start, source.split("\n").index("}", start) + 1)


class TestARowlessBraceAfterACopy:
    """A copy's rows own no ``{ ... }`` written after the copy's line.

    The regex path gives a row the first ``{`` of code from its line up to the next
    row's line (``reference_extraction._bodies``). A copy's rows sit on its
    ``instance`` or ``instantiate`` line, which opens no body, so none of them takes
    a brace that follows it.
    """

    def test_the_monitored_variant_holds_its_monitor(self):
        # A replace that matched nothing would make the variant a copy of
        # ``[instance]``, green on every engine.
        assert AFTER_INSTANCE.count(PUSH) == 1
        assert AFTER_A_MONITORED_INSTANCE.count(MONITORED_PUSH) == 1

    @pytest.mark.parametrize("source,action,copy_line", ROWLESS)
    def test_the_copys_row_sits_on_the_copys_line(
        self, tmp_path, source, action, copy_line
    ):
        # The shape the guard needs: the copy's action row on the copy's line, and
        # no row from there to the brace's end, so the brace lies in its window.
        path = str(tmp_path / "m.ivy")
        rows = list(
            _rows(extracted_files(tmp_path, {"m.ivy": source})[path][1].symbols)
        )
        lines = [
            row.range[0]
            for qualified, row in rows
            if qualified == action and row.decl_keyword == "action"
        ]
        assert lines == [_line(copy_line, source)]
        later = sorted({row.range[0] for _, row in rows if row.range[0] > lines[0]})
        assert later and later[0] > _proof_lines(source)[-1], later

    @pytest.mark.parametrize("source,action,copy_line", ROWLESS)
    def test_the_regex_path_reads_no_call_inside_the_brace(
        self, tmp_path, source, action, copy_line
    ):
        # The brace's names have no owner, the copy's action least of all. On the
        # base copy an unmonitored copy's rows sat in the module's body, so none
        # took the brace; a monitored copy's ``after`` row sat on the ``instance``
        # line there too, and took it.
        path = str(tmp_path / "m.ivy")
        rows = extracted_files(tmp_path, {"m.ivy": source})[path][1].symbols
        inside = _proof_lines(source)
        refs = extract_references_regex(source, path, rows)
        assert [(r.source_name, r.target_name) for r in refs if r.line in inside] == []

    @pytest.mark.parametrize("source,action,copy_line", ROWLESS)
    def test_both_builds_give_the_same_calls(self, tmp_path, source, action, copy_line):
        root = write_texts(tmp_path, {"m.ivy": source})
        live = calls_of(build_live(root, {}))
        assert live == calls_of(build_stored(root, {}))
        assert live == {
            ((action, "m.ivy"), ("target", "m.ivy")),
            (("own_written", "m.ivy"), (action, "m.ivy")),
        }


# A same-file module copied by ``instantiate``, with no brace after it: once inside an
# object, once at top level, where the copy's names are the module's own (``push``).
# The stored build finds an ``instantiate`` copy's rows only on the ``instantiate``
# line, where they now sit; on the base engine they sat on the module's member
# lines, so only the live build had the copy's edge.
INSTANTIATE_HEAD = """#lang ivy1.7

type pos
type byte

action target(c:byte) = {}

module arr(dom,rng) = {
    action push(c:rng) = {
        call target(c)
    }
}

"""
INSTANTIATED = [
    pytest.param(
        INSTANTIATE_HEAD
        + "object z = {\n    instantiate arr(pos,byte)\n}\n"
        + "\naction own_written(c:byte) = {\n    call z.push(c)\n}\n",
        "z.push",
        id="in_an_object",
    ),
    pytest.param(
        INSTANTIATE_HEAD
        + "instantiate arr(pos,byte)\n"
        + "\naction own_written(c:byte) = {\n    call push(c)\n}\n",
        "push",
        id="at_top_level",
    ),
]


class TestASameFileInstantiate:
    """Both builds give a same-file ``instantiate`` copy's ``CALLS`` edges."""

    @pytest.mark.parametrize("source,action", INSTANTIATED)
    def test_both_builds_give_the_same_calls(self, tmp_path, source, action):
        root = write_texts(tmp_path, {"m.ivy": source})
        live = calls_of(build_live(root, {}))
        assert live == calls_of(build_stored(root, {}))
        assert live == {
            ((action, "m.ivy"), ("target", "m.ivy")),
            (("own_written", "m.ivy"), (action, "m.ivy")),
        }


# A copy in a file holding a ``...`` continuation, below a written object
# ``wrap.tdata`` whose ``action append`` is the nearest one above the copy's
# ``instance`` line. The copy's rows keep Ivy's names, as
# ``DeclarationScopes.qualified_declaration`` keeps a copy's: requalified from the
# ``instance`` line, the copy's ``append`` would read ``wrap.tdata.append``, and its
# call (named ``tdata.append``) would leave no node.
CONTINUED = """#lang ivy1.7

type pos
type byte

action target(c:byte) = {}

module arr(dom,rng) = {
    action append(c:rng) = {
        call target(c)
    }
}

object spare = { ...
    action idle = {}
}

object wrap = {
    object tdata = {
        action append(c:byte)
    }
}

instance tdata : arr(pos,byte)
"""


class TestACopyInAFileWithAContinuation:
    """A copy's located declarations keep Ivy's names beside a ``...`` continuation.

    A copy's declarations that Ivy locates at the ``instance`` line keep Ivy's
    names; the action Ivy makes of a copy's monitor body has no location of its
    own and is read as any monitor body is.
    """

    def test_the_copys_row_keeps_its_name(self, tmp_path):
        path = tmp_path / "m.ivy"
        path.write_text(CONTINUED)
        result = IvyParserWrapper().parse(CONTINUED, filename=str(path))
        assert result.success, result.errors
        rows = ast_to_symbols(result.ast, str(path), CONTINUED)
        assert sorted(
            (qualified, row.range[0])
            for qualified, row in _rows(rows)
            if qualified.endswith("tdata.append") and row.decl_keyword == "action"
        ) == [
            ("tdata.append", _line("instance tdata :", CONTINUED)),
            ("wrap.tdata.append", _line("        action append(", CONTINUED)),
        ]

    def test_the_copys_calls_edge_is_kept(self, build, tmp_path):
        model = build(write_texts(tmp_path, {"m.ivy": CONTINUED}), {})
        assert (("tdata.append", "m.ivy"), ("target", "m.ivy")) in calls_of(model)


# A copy written inside a ``...`` continuation object. Ivy's parse names it with the
# object around it, ``frame.tdata``, and its action ``frame.tdata.push``; the copy's
# row keeps the name its call's reference carries, so the live build keeps the call's
# ``CALLS`` edge. Tier 1 gives the copy one top-level ``instance`` row named
# ``frame.tdata``, with no ``frame`` row above it; the stored build's copy step finds
# it by the last part of its name, ``tdata``, the written name's, so the stored
# build keeps the edge too.
IN_A_CONTINUATION = """#lang ivy1.7

type pos
type byte

action target(c:byte) = {}

module arr(dom,rng) = {
    action push(c:rng) = {
        call target(c)
    }
}

object frame = { ...
    instance tdata : arr(pos,byte)
}
"""


class TestACopyInsideAContinuation:
    """A copy inside a ``...`` continuation keeps the name its call carries.

    Ivy names that copy ``frame.tdata.*``, keeping the object around it, and both
    builds keep the copy's ``CALLS`` edge.
    """

    def test_the_copys_row_has_its_calls_source_name(self, tmp_path):
        path = tmp_path / "m.ivy"
        path.write_text(IN_A_CONTINUATION)
        result = IvyParserWrapper().parse(IN_A_CONTINUATION, filename=str(path))
        assert result.success, result.errors
        rows = ast_to_symbols(result.ast, str(path), IN_A_CONTINUATION)
        refs = extract_references_from_ast(result.ast, str(path), IN_A_CONTINUATION)
        # The name is Ivy's parse's, ``frame.tdata.push``, on the row and the call.
        assert [
            qualified
            for qualified, row in _rows(rows)
            if qualified.endswith("tdata.push") and row.decl_keyword == "action"
        ] == ["frame.tdata.push"]
        assert [r.source_name for r in refs if r.target_name == "target"] == [
            "frame.tdata.push"
        ]

    def test_the_live_build_keeps_the_copys_calls_edge(self, tmp_path):
        model = build_live(write_texts(tmp_path, {"m.ivy": IN_A_CONTINUATION}), {})
        assert (("frame.tdata.push", "m.ivy"), ("target", "m.ivy")) in calls_of(model)

    def test_the_stored_build_keeps_the_copys_calls_edge(self, tmp_path):
        model = build_stored(write_texts(tmp_path, {"m.ivy": IN_A_CONTINUATION}), {})
        assert (("frame.tdata.push", "m.ivy"), ("target", "m.ivy")) in calls_of(model)


# The copies below are each of ``INSTANTIATE_HEAD``'s module, whose ``push`` calls
# ``target``, as ``IN_A_CONTINUATION``'s does; the comment above each names the
# action Ivy's parse gives the copy's ``push``, its ``CALLS`` edge's source. Ivy's
# parser declares no object for a ``...`` continuation, so no object around one
# prefixes the names inside it.

# ``instantiate`` inside the continuation: ``frame.push``.
INSTANTIATED_IN_A_CONTINUATION = (
    INSTANTIATE_HEAD + "object frame = { ...\n    instantiate arr(pos,byte)\n}\n"
)
# A member of the continuation's own, then the copy: ``frame.tdata.push``.
AFTER_A_MEMBER = INSTANTIATE_HEAD + (
    "object frame = { ...\n"
    "    action idle = {}\n"
    "    instance tdata : arr(pos,byte)\n"
    "}\n"
)
# The continuation inside a plain object ``a``: ``frame.push``, without ``a``, which
# declares no ``frame``.
INSTANTIATED_IN_AN_OBJECTS_CONTINUATION = INSTANTIATE_HEAD + (
    "object a = {\n"
    "    object frame = { ...\n"
    "        instantiate arr(pos,byte)\n"
    "    }\n"
    "}\n"
)
# The same beside a module named ``frame`` that another module's body instantiates
# with no name: an ``instantiate`` naming only the module it copies declares no
# object, so ``a.frame``'s names stay decided.
BESIDE_AN_ANONYMOUS_INSTANTIATE = INSTANTIATE_HEAD + (
    "module frame = {\n"
    "    action other = {}\n"
    "}\n"
    "\n"
    "module wrap = {\n"
    "    instantiate frame\n"
    "}\n"
    "\n"
    "object a = {\n"
    "    object frame = { ...\n"
    "        instantiate arr(pos,byte)\n"
    "    }\n"
    "}\n"
)
# The same with ``instance``: ``frame.tdata.push``.
INSTANCE_IN_AN_OBJECTS_CONTINUATION = INSTANTIATE_HEAD + (
    "object a = {\n"
    "    object frame = { ...\n"
    "        instance tdata : arr(pos,byte)\n"
    "    }\n"
    "}\n"
)
# A continuation inside a continuation: ``inner.push``, the innermost one's name
# alone, as neither declares an object.
INSTANTIATED_IN_A_NESTED_CONTINUATION = INSTANTIATE_HEAD + (
    "object frame = { ...\n"
    "    object inner = { ...\n"
    "        instantiate arr(pos,byte)\n"
    "    }\n"
    "}\n"
)
# A module holding a continuation object of its own, ``y``, copied inside
# ``frame``'s continuation: the copy's ``push`` is ``frame.push`` and its ``idle``
# ``y.idle``, as ``frame`` declares no ``y``. So the copy's rows carry two heads, and
# only ``frame``, the continuation around the copy's line, is the copy's.
OWN_CONTINUATION = "    object y = { ...\n        action idle = {}\n    }\n"
HOLDING_A_CONTINUATION = INSTANTIATED_IN_A_CONTINUATION.replace(
    "module arr(dom,rng) = {\n", "module arr(dom,rng) = {\n" + OWN_CONTINUATION, 1
)
# The same with the module's own continuation calling ``target``: its copied rows lie
# in ``frame``'s body, on the copy's line, but are not named with ``frame``.
HOLDING_A_CALLING_CONTINUATION = HOLDING_A_CONTINUATION.replace(
    "        action idle = {}\n",
    "        action idle = {\n            call target(0)\n        }\n",
    1,
)
# Two copies in ``frame``'s continuation, beside two continuations holding none.
TWO_COPIES_BESIDE_TWO_CONTINUATIONS = (
    INSTANTIATED_IN_A_CONTINUATION.replace(
        "    instantiate arr(pos,byte)\n",
        "    instantiate arr(pos,byte)\n    instantiate arr(byte,pos)\n",
        1,
    )
    + "\nobject spare = { ...\n    action idle = {}\n}\n"
    + "\nobject other = { ...\n    action idle = {}\n}\n"
)
# No continuation around the copy: a plain object, ``frame.tdata.push``; a plain
# object inside the continuation, ``frame.inner.tdata.push``, which Tier 1 gives an
# object row ``frame.inner`` holding the copy's row; ``instantiate`` in a plain
# object, ``frame.push``, and at the top level, ``push``.
INSTANCE_IN_AN_OBJECT = (
    INSTANTIATE_HEAD + "object frame = {\n    instance tdata : arr(pos,byte)\n}\n"
)
IN_AN_OBJECT_IN_A_CONTINUATION = INSTANTIATE_HEAD + (
    "object frame = { ...\n"
    "    object inner = {\n"
    "        instance tdata : arr(pos,byte)\n"
    "    }\n"
    "}\n"
)
INSTANTIATED_IN_AN_OBJECT = (
    INSTANTIATE_HEAD + "object frame = {\n    instantiate arr(pos,byte)\n}\n"
)
INSTANTIATED_AT_TOP_LEVEL = INSTANTIATE_HEAD + "instantiate arr(pos,byte)\n"

# Each copy and the action Ivy's parse names its ``push``.
AROUND_A_CONTINUATION = [
    pytest.param(IN_A_CONTINUATION, "frame.tdata.push", id="instance_in_it"),
    pytest.param(INSTANTIATED_IN_A_CONTINUATION, "frame.push", id="instantiate_in_it"),
    pytest.param(AFTER_A_MEMBER, "frame.tdata.push", id="instance_after_a_member"),
    pytest.param(
        INSTANTIATED_IN_AN_OBJECTS_CONTINUATION,
        "frame.push",
        id="instantiate_in_it_in_an_object",
    ),
    pytest.param(
        BESIDE_AN_ANONYMOUS_INSTANTIATE,
        "frame.push",
        id="instantiate_in_it_beside_an_anonymous_instantiate",
    ),
    pytest.param(
        INSTANCE_IN_AN_OBJECTS_CONTINUATION,
        "frame.tdata.push",
        id="instance_in_it_in_an_object",
    ),
    pytest.param(
        INSTANTIATED_IN_A_NESTED_CONTINUATION, "inner.push", id="instantiate_nested"
    ),
    pytest.param(
        HOLDING_A_CONTINUATION, "frame.push", id="instantiate_of_a_continued_module"
    ),
    pytest.param(
        INSTANCE_IN_AN_OBJECT, "frame.tdata.push", id="instance_no_continuation"
    ),
    pytest.param(
        IN_AN_OBJECT_IN_A_CONTINUATION,
        "frame.inner.tdata.push",
        id="instance_in_an_object_in_it",
    ),
    pytest.param(
        INSTANTIATED_IN_AN_OBJECT, "frame.push", id="instantiate_no_continuation"
    ),
    pytest.param(INSTANTIATED_AT_TOP_LEVEL, "push", id="instantiate_at_top_level"),
]

# Each copy Tier 1 gives dotted rows at the file's top level: the opening of its
# line, and the names of the top-level rows on it.
DOTTED_AT_TOP_LEVEL = [
    pytest.param(
        IN_A_CONTINUATION, "    instance tdata :", ["frame.tdata"], id="instance_in_it"
    ),
    pytest.param(
        INSTANTIATED_IN_A_CONTINUATION,
        "    instantiate arr(",
        ["frame.push"],
        id="instantiate_in_it",
    ),
    pytest.param(
        AFTER_A_MEMBER,
        "    instance tdata :",
        ["frame.tdata"],
        id="instance_after_a_member",
    ),
    pytest.param(
        INSTANTIATED_IN_AN_OBJECTS_CONTINUATION,
        "        instantiate arr(",
        ["frame.push"],
        id="instantiate_in_it_in_an_object",
    ),
    pytest.param(
        INSTANCE_IN_AN_OBJECTS_CONTINUATION,
        "        instance tdata :",
        ["frame.tdata"],
        id="instance_in_it_in_an_object",
    ),
    pytest.param(
        INSTANTIATED_IN_A_NESTED_CONTINUATION,
        "        instantiate arr(",
        ["inner.push"],
        id="instantiate_nested",
    ),
    pytest.param(
        HOLDING_A_CONTINUATION,
        "    instantiate arr(",
        ["frame.push", "y.idle"],
        id="instantiate_of_a_continued_module",
    ),
]


# An ``around`` body split at its ``...``, in an object ``g``: the ``...`` follows a
# statement, never the body's ``{`` (Ivy's action sequence is never empty), so it
# opens no continuation. A copy follows it in ``g``'s body, and an ``include`` line
# follows ``g``, which leaves undecided every copy in a continuation it follows: the
# copy keeps its edge only while the ``around``'s ``...`` opens none. The same object
# written as a continuation is the control.
AN_AROUND = INSTANTIATE_HEAD + (
    "object g = {\n"
    "    action foo = {}\n"
    "    around foo {\n"
    "        require true;\n"
    "        ...\n"
    "        ensure true\n"
    "    }\n"
    "    action bar = {}\n"
    "    instantiate arr(pos,byte)\n"
    "}\n"
    "\n"
    "include n\n"
)
CONTINUED_AROUND = AN_AROUND.replace("object g = {", "object g = { ...", 1)
# A continuation the text never closes, and one whose header names no object, each
# holding a copy line: Tier 1 reads neither file.
UNCLOSED = INSTANTIATE_HEAD + "object frame = { ...\n    instantiate arr(pos,byte)\n"
UNNAMED = INSTANTIATE_HEAD + "object = { ...\n    instantiate arr(pos,byte)\n}\n"

# The times the copy step lexes a build's files: never one with no ``...``
# (``INSTANTIATED_AT_TOP_LEVEL``); never for an ``instance`` line whose row it does not
# find, here in a module no line copies, beside a continuation of the file's own; once
# for an ``instantiate`` line there, whose enclosing scopes it reads before its rows;
# once for a file with two copies, each in a continuation; an included file only when
# it has a row of the continued object.
SPARE_CONTINUATION = "\nobject spare = { ...\n    action idle = {}\n}\n"
INCLUDING_A_COPY = INSTANTIATE_HEAD.replace(
    "#lang ivy1.7\n", "#lang ivy1.7\ninclude n\n", 1
) + ("object frame = { ...\n    instantiate arr(pos,byte)\n}\n")
LEXED = [
    pytest.param(
        {"m.ivy": INSTANTIATED_AT_TOP_LEVEL}, 0, id="no_continuation_in_the_file"
    ),
    pytest.param(
        {
            "m.ivy": INSTANTIATE_HEAD
            + "module outer(d) = {\n    instance tdata : arr(d,byte)\n}\n"
            + SPARE_CONTINUATION
        },
        0,
        id="an_instance_line_with_no_row",
    ),
    pytest.param(
        {
            "m.ivy": INSTANTIATE_HEAD
            + "module outer(d) = {\n    instantiate arr(d,byte)\n}\n"
            + SPARE_CONTINUATION
        },
        1,
        id="an_instantiate_line_with_no_row",
    ),
    pytest.param(
        {
            "m.ivy": INSTANTIATED_IN_A_CONTINUATION
            + "\nobject other = { ...\n    instantiate arr(pos,byte)\n}\n"
        },
        1,
        id="two_copies_in_continuations",
    ),
    pytest.param(
        {"m.ivy": INCLUDING_A_COPY, "n.ivy": "#lang ivy1.7\n\naction idle = {}\n"},
        1,
        id="an_included_file_without_the_object",
    ),
    pytest.param(
        {
            "m.ivy": INCLUDING_A_COPY,
            "n.ivy": "#lang ivy1.7\n\nobject frame = {\n    action idle = {}\n}\n",
        },
        2,
        id="an_included_file_with_the_object",
    ),
]

# A name written in the copy's module resolves as Ivy reads it where the copy is
# written: through a continuation's body as through an object's. The module's ``pop``
# calls its own ``push``; or its ``push`` calls ``idle``, which the module does not
# declare. A decoy is an unrelated top-level action of the called name, which the
# copy's call must not reach unless Ivy's name is the decoy's.
POP = "    action pop(c:rng) = {\n        call push(c)\n    }\n"
CALLING_IDLE = (
    "    action push(c:rng) = {\n        call target(c);\n        call idle\n    }\n"
)
PUSH_DECOY = "\naction push(c:byte) = {}\n"
IDLE_DECOY = "\naction idle = {}\n"
# ``frame.pop`` calls ``frame.push``, inside the continuation or inside ``a``'s.
POP_IN_IT = INSTANTIATED_IN_A_CONTINUATION.replace(PUSH, PUSH + POP, 1)
POP_IN_AN_OBJECTS = INSTANTIATED_IN_AN_OBJECTS_CONTINUATION.replace(PUSH, PUSH + POP, 1)
# ``idle`` declared beside the copy in the same body: ``frame.idle``, for both forms.
IDLE_BESIDE_INSTANTIATE = INSTANTIATE_HEAD.replace(PUSH, CALLING_IDLE, 1) + (
    "object frame = { ...\n"
    "    action idle = {}\n"
    "    instantiate arr(pos,byte)\n"
    "}\n"
)
IDLE_BESIDE_INSTANCE = AFTER_A_MEMBER.replace(PUSH, CALLING_IDLE, 1)
# ``idle`` in an outer continuation: ``frame.idle`` from ``inner``'s copy.
IDLE_IN_AN_OUTER_CONTINUATION = INSTANTIATE_HEAD.replace(PUSH, CALLING_IDLE, 1) + (
    "object frame = { ...\n"
    "    action idle = {}\n"
    "    object inner = { ...\n"
    "        instantiate arr(pos,byte)\n"
    "    }\n"
    "}\n"
)
# ``idle`` beside a plain object holding the copy: ``frame.idle``, called from
# ``frame.inner.tdata``'s ``push``.
IDLE_BESIDE_AN_OBJECT = INSTANTIATE_HEAD.replace(PUSH, CALLING_IDLE, 1) + (
    "object frame = { ...\n"
    "    action idle = {}\n"
    "    object inner = {\n"
    "        instance tdata : arr(pos,byte)\n"
    "    }\n"
    "}\n"
)
# ``a``'s continuation: the call is ``frame.idle``, while Tier 1 names the file's own
# declaration with ``a`` put back, ``a.frame.idle``, so no node is the call's and
# neither build has its edge; least of all to the decoy.
IDLE_BESIDE_IN_AN_OBJECTS = INSTANTIATE_HEAD.replace(PUSH, CALLING_IDLE, 1) + (
    "object a = {\n"
    "    object frame = { ...\n"
    "        action idle = {}\n"
    "        instantiate arr(pos,byte)\n"
    "    }\n"
    "}\n"
)
IDLE_BESIDE_INSTANCE_IN_AN_OBJECTS = IDLE_BESIDE_IN_AN_OBJECTS.replace(
    "        instantiate arr(pos,byte)\n", "        instance tdata : arr(pos,byte)\n", 1
)
# ``idle`` inside a plain object in the continuation, or in another body of the same
# name: not this body's, so the call stays ``idle``, and the decoy is its callee.
IDLE_IN_AN_OBJECT_IN_IT = INSTANTIATE_HEAD.replace(PUSH, CALLING_IDLE, 1) + (
    "object frame = { ...\n"
    "    object inner = {\n"
    "        action idle = {}\n"
    "    }\n"
    "    instantiate arr(pos,byte)\n"
    "}\n"
)
IDLE_IN_ANOTHER_BODY = INSTANTIATE_HEAD.replace(PUSH, CALLING_IDLE, 1) + (
    "object frame = { ...\n"
    "    action idle = {}\n"
    "}\n"
    "\n"
    "object frame = { ...\n"
    "    instantiate arr(pos,byte)\n"
    "}\n"
)
# An ``export idle`` in the continuation's body: Tier 1 gives it a top-level row named
# ``idle`` on its line, in the body, which is no member of the continuation, so the
# copy's ``idle`` stays the top-level action's, as Ivy reads it.
EXPORT_BESIDE_INSTANTIATE = (
    INSTANTIATE_HEAD.replace(PUSH, CALLING_IDLE, 1)
    + IDLE_DECOY
    + "\nobject frame = { ...\n    export idle\n    instantiate arr(pos,byte)\n}\n"
)
# Each fixture, the edges (source, callee) the stored build has, as the live build
# does, and those it does not have.
CALLS_IN_A_CONTINUATION = [
    pytest.param(POP_IN_IT, [("frame.pop", "frame.push")], [], id="own_member"),
    pytest.param(
        POP_IN_IT + PUSH_DECOY,
        [("frame.pop", "frame.push")],
        [("frame.pop", "push")],
        id="own_member_decoyed",
    ),
    pytest.param(
        POP_IN_AN_OBJECTS, [("frame.pop", "frame.push")], [], id="own_member_in_a"
    ),
    pytest.param(
        POP_IN_AN_OBJECTS + PUSH_DECOY,
        [("frame.pop", "frame.push")],
        [("frame.pop", "push")],
        id="own_member_in_a_decoyed",
    ),
    pytest.param(
        IDLE_BESIDE_INSTANTIATE,
        [("frame.push", "frame.idle")],
        [],
        id="sibling_of_instantiate",
    ),
    pytest.param(
        IDLE_BESIDE_INSTANTIATE + IDLE_DECOY,
        [("frame.push", "frame.idle")],
        [("frame.push", "idle")],
        id="sibling_of_instantiate_decoyed",
    ),
    pytest.param(
        IDLE_BESIDE_INSTANCE,
        [("frame.tdata.push", "frame.idle")],
        [],
        id="sibling_of_instance",
    ),
    pytest.param(
        IDLE_BESIDE_INSTANCE + IDLE_DECOY,
        [("frame.tdata.push", "frame.idle")],
        [("frame.tdata.push", "idle")],
        id="sibling_of_instance_decoyed",
    ),
    pytest.param(
        IDLE_IN_AN_OUTER_CONTINUATION,
        [("inner.push", "frame.idle")],
        [],
        id="sibling_in_an_outer_continuation",
    ),
    pytest.param(
        IDLE_BESIDE_AN_OBJECT,
        [("frame.inner.tdata.push", "frame.idle")],
        [],
        id="sibling_of_an_object_holding_the_copy",
    ),
    pytest.param(
        IDLE_BESIDE_IN_AN_OBJECTS + IDLE_DECOY,
        [("frame.push", "target")],
        [("frame.push", "idle")],
        id="sibling_in_a_decoyed",
    ),
    pytest.param(
        IDLE_BESIDE_INSTANCE_IN_AN_OBJECTS + IDLE_DECOY,
        [("frame.tdata.push", "target")],
        [("frame.tdata.push", "idle")],
        id="sibling_of_instance_in_a_decoyed",
    ),
    pytest.param(
        IDLE_IN_AN_OBJECT_IN_IT + IDLE_DECOY,
        [("frame.push", "idle")],
        [],
        id="an_objects_member_decoyed",
    ),
    pytest.param(
        IDLE_IN_ANOTHER_BODY + IDLE_DECOY,
        [("frame.push", "idle")],
        [],
        id="another_bodys_member_decoyed",
    ),
    pytest.param(
        EXPORT_BESIDE_INSTANTIATE,
        [("frame.push", "idle")],
        [],
        id="an_exported_name_is_no_member",
    ),
]

# A continuation of an object declared plainly, ``object frame = { ... }`` with no
# ``...``. Ivy's parser hands the continuation's body the names the latest plain
# declaration read before it defined, with those each continuation of the object
# read since then declared, and reads a file it merges where its ``include`` line
# stands. The stored build decides those names, and the copy's call is exact,
# except in four cases (``UNDECIDED``, ``UNREAD``), where the copy gives no edge:
# missing, never wrong. They are: an ``include`` line after the body; the object's
# other bodies in more than one file, the copy's own (before the copy) counting as
# one; an empty declaration, ``object frame = {}``, read before the copy; a file of
# the include closure the build did not read that declares or continues the object,
# or does not open. Otherwise the call is ``frame.idle`` when an included file
# (``n``) declares ``frame`` plainly, whatever the File scope, which decides only
# whether that name reaches ``n``'s node, and ``idle`` when no file the copy's
# includes does. The module's ``push`` calls ``idle``, or ``helper``, which an
# earlier or a later body declares.
IDLE_MODULE = INSTANTIATE_HEAD.replace(PUSH, CALLING_IDLE, 1)
HELPER_MODULE = IDLE_MODULE.replace("call idle", "call helper", 1)
PLAIN_FRAME = "object frame = {\n    action idle = {}\n}\n\n"
OTHER_FRAME = "object frame = {\n    action other = {}\n}\n\n"
HELPER_BODY = "object frame = { ...\n    action helper = {}\n}\n\n"
IATE_IN_FRAME = "object frame = { ...\n    instantiate arr(pos,byte)\n}\n"
INST_IN_FRAME = "object frame = { ...\n    instance tdata : arr(pos,byte)\n}\n"
HELPER_DECOY = "\naction helper = {}\n"
N_FRAME = "#lang ivy1.7\n\nobject frame = {\n    action idle = {}\n}\n"
# An argument resolves through the same scopes: ``h`` is the continued ``frame``'s,
# so the copy's ``t.go`` is ``frame.h.go``.
ARG_MODULE = """#lang ivy1.7

action target = {}

module arr(t) = {
    action push = {
        call target;
        call t.go
    }
}

"""
N_FRAME_H = (
    "#lang ivy1.7\n\nobject frame = {\n    object h = {\n        action go = {}\n"
    "    }\n}\n"
)
H_DECOY = "\nobject h = {\n    action go = {}\n}\n"
M_AND_N = {"m.ivy": {"m.ivy", "n.ivy"}}
P_FRAME = "#lang ivy1.7\n\nobject frame = {\n    action other = {}\n}\n"
O_CONTINUING = (
    "#lang ivy1.7\ninclude n\n\nobject frame = { ...\n    action helper = {}\n}\n"
)
# The corpus's shape (``tls_stack/tls_protocol.ivy:20`` continuing
# ``tls_record.ivy:17``): an included file declares ``tls`` plainly, and the
# including file continues it with two ``instance`` copies, after its ``include``
# lines; the copies' calls read ``tls``'s members, never the decoys. As in the
# corpus, a copy's argument is a member of ``tls`` (``handshake``, Ivy's
# ``tls.handshake``), and another included file holds ``tls_…`` names, an object
# that is an argument (``tls_deser``) and one in a module's body, which the
# accounting ignores: they are not ``tls``.
N_TLS = (
    "#lang ivy1.7\n\nobject tls = {\n    object handshake = {\n        type this\n"
    "        action go = {}\n    }\n    action record_send(h:handshake) = {}\n}\n"
)
D_TLS = (
    "#lang ivy1.7\n\nobject tls_deser = {\n    action parse = {}\n}\n\n"
    "module tls_mod = {\n    object tls_like = {}\n}\n"
)
M_TLS = """#lang ivy1.7
include n
include d

action target(h:tls.handshake) = {}

module vector(t) = {
    action append(x:t) = {
        call target(x);
        call t.go
    }
}

module deserializer(t,d) = {
    action deserialize(x:t) = {
        call record_send(x);
        call d.parse
    }
}

object tls = { ...
    instance handshakes : vector(handshake)
    instance handshake_parser : deserializer(handshake,tls_deser)
}

action record_send(h:tls.handshake) = {}

object handshake = {
    action go = {}
}
"""


def _including(source: str, *names: str) -> str:
    """Return *source* with an ``include`` line of each of *names* after ``#lang``."""
    lines = "".join(f"include {name}\n" for name in names)
    return source.replace("#lang ivy1.7\n", "#lang ivy1.7\n" + lines, 1)


# Each fixture's files, the File scopes, and the edges (source, its file, callee, its
# file) the stored build has, as the live build does, and those it does not have.
PLAIN_DECLARATIONS = [
    pytest.param(
        {
            "m.ivy": _including(IDLE_MODULE, "n") + IATE_IN_FRAME + IDLE_DECOY,
            "n.ivy": N_FRAME,
        },
        {},
        [("frame.push", "m.ivy", "target", "m.ivy")],
        [("frame.push", "m.ivy", "idle", "m.ivy")],
        id="included_instantiate_file_only",
    ),
    pytest.param(
        {
            "m.ivy": _including(IDLE_MODULE, "n") + IATE_IN_FRAME + IDLE_DECOY,
            "n.ivy": N_FRAME,
        },
        M_AND_N,
        [("frame.push", "m.ivy", "frame.idle", "n.ivy")],
        [("frame.push", "m.ivy", "idle", "m.ivy")],
        id="included_instantiate_m_and_n",
    ),
    pytest.param(
        {
            "m.ivy": _including(IDLE_MODULE, "n") + INST_IN_FRAME + IDLE_DECOY,
            "n.ivy": N_FRAME,
        },
        {},
        [("frame.tdata.push", "m.ivy", "target", "m.ivy")],
        [("frame.tdata.push", "m.ivy", "idle", "m.ivy")],
        id="included_instance_file_only",
    ),
    pytest.param(
        {
            "m.ivy": _including(IDLE_MODULE, "n") + INST_IN_FRAME + IDLE_DECOY,
            "n.ivy": N_FRAME,
        },
        M_AND_N,
        [("frame.tdata.push", "m.ivy", "frame.idle", "n.ivy")],
        [("frame.tdata.push", "m.ivy", "idle", "m.ivy")],
        id="included_instance_m_and_n",
    ),
    pytest.param(
        {"m.ivy": IDLE_MODULE + IATE_IN_FRAME + IDLE_DECOY, "n.ivy": N_FRAME},
        {},
        [("frame.push", "m.ivy", "idle", "m.ivy")],
        [("frame.push", "m.ivy", "frame.idle", "n.ivy")],
        id="not_included_file_only",
    ),
    pytest.param(
        {"m.ivy": IDLE_MODULE + IATE_IN_FRAME + IDLE_DECOY, "n.ivy": N_FRAME},
        M_AND_N,
        [("frame.push", "m.ivy", "idle", "m.ivy")],
        [("frame.push", "m.ivy", "frame.idle", "n.ivy")],
        id="not_included_m_and_n",
    ),
    pytest.param(
        {"m.ivy": IDLE_MODULE + PLAIN_FRAME + IATE_IN_FRAME + IDLE_DECOY},
        {},
        [("frame.push", "m.ivy", "frame.idle", "m.ivy")],
        [("frame.push", "m.ivy", "idle", "m.ivy")],
        id="same_file_instantiate",
    ),
    pytest.param(
        {"m.ivy": IDLE_MODULE + PLAIN_FRAME + INST_IN_FRAME + IDLE_DECOY},
        {},
        [("frame.tdata.push", "m.ivy", "frame.idle", "m.ivy")],
        [("frame.tdata.push", "m.ivy", "idle", "m.ivy")],
        id="same_file_instance",
    ),
    pytest.param(
        {"m.ivy": IDLE_MODULE + IATE_IN_FRAME + "\n" + PLAIN_FRAME + IDLE_DECOY},
        {},
        [("frame.push", "m.ivy", "idle", "m.ivy")],
        [("frame.push", "m.ivy", "frame.idle", "m.ivy")],
        id="plain_after_the_copy",
    ),
    pytest.param(
        {"m.ivy": IDLE_MODULE + PLAIN_FRAME + OTHER_FRAME + IATE_IN_FRAME + IDLE_DECOY},
        {},
        [("frame.push", "m.ivy", "idle", "m.ivy")],
        [("frame.push", "m.ivy", "frame.idle", "m.ivy")],
        id="latest_of_two_plain",
    ),
    pytest.param(
        {
            "m.ivy": IDLE_MODULE
            + PLAIN_FRAME
            + IATE_IN_FRAME
            + "\n"
            + OTHER_FRAME
            + IDLE_DECOY
        },
        {},
        [("frame.push", "m.ivy", "frame.idle", "m.ivy")],
        [("frame.push", "m.ivy", "idle", "m.ivy")],
        id="plain_before_and_after_the_copy",
    ),
    pytest.param(
        {
            "m.ivy": HELPER_MODULE
            + PLAIN_FRAME
            + HELPER_BODY
            + IATE_IN_FRAME
            + HELPER_DECOY
        },
        {},
        [("frame.push", "m.ivy", "frame.helper", "m.ivy")],
        [("frame.push", "m.ivy", "helper", "m.ivy")],
        id="earlier_body_after_a_plain",
    ),
    pytest.param(
        {
            "m.ivy": HELPER_MODULE
            + HELPER_BODY
            + PLAIN_FRAME
            + IATE_IN_FRAME
            + HELPER_DECOY
        },
        {},
        [("frame.push", "m.ivy", "helper", "m.ivy")],
        [("frame.push", "m.ivy", "frame.helper", "m.ivy")],
        id="earlier_body_before_the_plain",
    ),
    pytest.param(
        {
            "m.ivy": _including(HELPER_MODULE, "n")
            + IATE_IN_FRAME
            + "\n"
            + HELPER_BODY
            + HELPER_DECOY,
            "n.ivy": N_FRAME,
        },
        {},
        [("frame.push", "m.ivy", "helper", "m.ivy")],
        [("frame.push", "m.ivy", "frame.helper", "m.ivy")],
        id="later_body",
    ),
    pytest.param(
        {
            "m.ivy": HELPER_MODULE
            + PLAIN_FRAME
            + IATE_IN_FRAME
            + "\n"
            + HELPER_BODY
            + HELPER_DECOY
        },
        {},
        [("frame.push", "m.ivy", "helper", "m.ivy")],
        [("frame.push", "m.ivy", "frame.helper", "m.ivy")],
        id="later_body_after_a_plain",
    ),
    # An empty declaration read after the copy changes nothing the copy reads.
    pytest.param(
        {
            "m.ivy": _including(IDLE_MODULE, "n")
            + IATE_IN_FRAME
            + "\nobject frame = {}\n"
            + IDLE_DECOY,
            "n.ivy": N_FRAME,
        },
        M_AND_N,
        [("frame.push", "m.ivy", "frame.idle", "n.ivy")],
        [("frame.push", "m.ivy", "idle", "m.ivy")],
        id="empty_after_the_copy",
    ),
    pytest.param(
        {
            "m.ivy": _including(ARG_MODULE, "n")
            + "object frame = { ...\n    instance tdata : arr(h)\n}\n"
            + H_DECOY,
            "n.ivy": N_FRAME_H,
        },
        {},
        [("frame.tdata.push", "m.ivy", "target", "m.ivy")],
        [("frame.tdata.push", "m.ivy", "h.go", "m.ivy")],
        id="argument_file_only",
    ),
    pytest.param(
        {
            "m.ivy": _including(ARG_MODULE, "n")
            + "object frame = { ...\n    instance tdata : arr(h)\n}\n"
            + H_DECOY,
            "n.ivy": N_FRAME_H,
        },
        M_AND_N,
        [("frame.tdata.push", "m.ivy", "frame.h.go", "n.ivy")],
        [("frame.tdata.push", "m.ivy", "h.go", "m.ivy")],
        id="argument_m_and_n",
    ),
    # ``type frame`` beside a continuation in the included file: a sort, not a plain
    # declaration, so ``idle`` stays the decoy's though ``n`` names ``frame.idle``.
    pytest.param(
        {
            "m.ivy": _including(IDLE_MODULE, "n") + IATE_IN_FRAME + IDLE_DECOY,
            "n.ivy": "#lang ivy1.7\n\ntype frame\n\n"
            "object frame = { ...\n    action idle = {}\n}\n",
        },
        M_AND_N,
        [("frame.push", "m.ivy", "idle", "m.ivy")],
        [("frame.push", "m.ivy", "frame.idle", "n.ivy")],
        id="a_type_of_the_name_included",
    ),
    # The included file continues ``frame`` before its own plain declaration, which
    # starts the names afresh: ``helper`` stays the decoy's.
    pytest.param(
        {
            "m.ivy": _including(HELPER_MODULE, "n") + IATE_IN_FRAME + HELPER_DECOY,
            "n.ivy": "#lang ivy1.7\n\n" + HELPER_BODY + PLAIN_FRAME,
        },
        M_AND_N,
        [("frame.push", "m.ivy", "helper", "m.ivy")],
        [("frame.push", "m.ivy", "frame.helper", "n.ivy")],
        id="included_continuation_before_its_plain",
    ),
    # An ``isolate frame``, which Ivy continues as an ``object``.
    pytest.param(
        {
            "m.ivy": _including(IDLE_MODULE, "n") + IATE_IN_FRAME + IDLE_DECOY,
            "n.ivy": "#lang ivy1.7\n\nisolate frame = {\n    action idle = {}\n}\n",
        },
        M_AND_N,
        [("frame.push", "m.ivy", "frame.idle", "n.ivy")],
        [("frame.push", "m.ivy", "idle", "m.ivy")],
        id="included_isolate",
    ),
    pytest.param(
        {"m.ivy": M_TLS, "n.ivy": N_TLS, "d.ivy": D_TLS},
        {"m.ivy": {"m.ivy", "n.ivy", "d.ivy"}},
        [
            ("tls.handshake_parser.deserialize", "m.ivy", "tls.record_send", "n.ivy"),
            ("tls.handshake_parser.deserialize", "m.ivy", "tls_deser.parse", "d.ivy"),
            ("tls.handshakes.append", "m.ivy", "target", "m.ivy"),
            ("tls.handshakes.append", "m.ivy", "tls.handshake.go", "n.ivy"),
        ],
        [
            ("tls.handshake_parser.deserialize", "m.ivy", "record_send", "m.ivy"),
            ("tls.handshakes.append", "m.ivy", "handshake.go", "m.ivy"),
        ],
        id="the_corpus_tls_shape",
    ),
]

# Shapes whose inherited names the stored build does not decide, and the edges the
# stored build would have guessed (to the decoy, or to a member Ivy does not read
# there): an ``include`` line after the copy; two included files declaring
# ``frame``; an included file continuing it after another's declaration; the
# copy's own file and an included one both declaring or continuing it; an empty
# declaration, ``object frame = {}``, which Ivy reads as a fresh start and the lexer
# finds no body in, wherever it is read before the copy. So too every other header
# of ``frame`` that opens no body the copy step reads as declaring it: an empty one
# on the line of another object's body, or an empty ``class``; an ``extract``, which Ivy
# reads into ``frame`` without a fresh start; an ``instance frame : m``, with or
# without parameters, whose rows Ivy does not hand the continuation; a ``module
# frame``; and an ``object frame``
# inside a module's body, whose copy's name the lexer cannot know. The copy gives
# no edge.
EMPTY_FRAME = "object frame = {}\n\n"
ONE_LINE_EMPTY = "object y = { action a = {} } object frame = {}\n\n"
MODULE_DECLARING = (
    "module mk = {\n    object frame = {\n        action idle = {}\n    }\n}\n\n"
    "instantiate mk\n\n"
)
OTHER_MODULE = IDLE_MODULE.replace("call idle", "call other", 1)
HOLDER = "module holder = {\n    action other = {}\n}\n\n"
OTHER_DECOY = "\naction other = {}\n"
UNDECIDED = [
    pytest.param(
        {"m.ivy": IDLE_MODULE + PLAIN_FRAME + EMPTY_FRAME + IATE_IN_FRAME + IDLE_DECOY},
        {},
        [
            ("frame.push", "m.ivy", "frame.idle", "m.ivy"),
            ("frame.push", "m.ivy", "idle", "m.ivy"),
        ],
        id="empty_after_a_plain_in_the_copys_file",
    ),
    pytest.param(
        {
            "m.ivy": _including(IDLE_MODULE, "n", "p") + IATE_IN_FRAME + IDLE_DECOY,
            "n.ivy": N_FRAME,
            "p.ivy": "#lang ivy1.7\n\n" + EMPTY_FRAME,
        },
        {"m.ivy": {"m.ivy", "n.ivy", "p.ivy"}},
        [
            ("frame.push", "m.ivy", "frame.idle", "n.ivy"),
            ("frame.push", "m.ivy", "idle", "m.ivy"),
        ],
        id="empty_in_a_second_included_file",
    ),
    pytest.param(
        {
            "m.ivy": _including(IDLE_MODULE, "n")
            + EMPTY_FRAME
            + IATE_IN_FRAME
            + IDLE_DECOY,
            "n.ivy": N_FRAME,
        },
        M_AND_N,
        [
            ("frame.push", "m.ivy", "frame.idle", "n.ivy"),
            ("frame.push", "m.ivy", "idle", "m.ivy"),
        ],
        id="empty_in_the_copys_file_after_an_included_plain",
    ),
    pytest.param(
        {
            "m.ivy": _including(IDLE_MODULE, "n") + IATE_IN_FRAME + IDLE_DECOY,
            "n.ivy": N_FRAME + "\n" + EMPTY_FRAME,
        },
        M_AND_N,
        [
            ("frame.push", "m.ivy", "frame.idle", "n.ivy"),
            ("frame.push", "m.ivy", "idle", "m.ivy"),
        ],
        id="empty_after_the_included_plain",
    ),
    pytest.param(
        {
            "m.ivy": IDLE_MODULE + IATE_IN_FRAME + IDLE_DECOY + "\ninclude n\n",
            "n.ivy": N_FRAME,
        },
        M_AND_N,
        [
            ("frame.push", "m.ivy", "frame.idle", "n.ivy"),
            ("frame.push", "m.ivy", "idle", "m.ivy"),
        ],
        id="include_after_the_copy",
    ),
    pytest.param(
        {
            "m.ivy": _including(IDLE_MODULE, "n", "p") + IATE_IN_FRAME + IDLE_DECOY,
            "n.ivy": N_FRAME,
            "p.ivy": P_FRAME,
        },
        {"m.ivy": {"m.ivy", "n.ivy", "p.ivy"}},
        [
            ("frame.push", "m.ivy", "frame.idle", "n.ivy"),
            ("frame.push", "m.ivy", "idle", "m.ivy"),
        ],
        id="two_included_plain",
    ),
    pytest.param(
        {
            "m.ivy": _including(HELPER_MODULE, "n", "o") + IATE_IN_FRAME + HELPER_DECOY,
            "n.ivy": N_FRAME,
            "o.ivy": O_CONTINUING,
        },
        {"m.ivy": {"m.ivy", "n.ivy", "o.ivy"}},
        [("frame.push", "m.ivy", "helper", "m.ivy")],
        id="an_included_continuation_after_an_included_plain",
    ),
    pytest.param(
        {
            "m.ivy": _including(HELPER_MODULE, "n", "o") + INST_IN_FRAME + HELPER_DECOY,
            "n.ivy": N_FRAME,
            "o.ivy": O_CONTINUING,
        },
        {"m.ivy": {"m.ivy", "n.ivy", "o.ivy"}},
        [("frame.tdata.push", "m.ivy", "helper", "m.ivy")],
        id="an_included_continuation_after_an_included_plain_instance",
    ),
    pytest.param(
        {
            "m.ivy": _including(IDLE_MODULE, "n")
            + OTHER_FRAME
            + IATE_IN_FRAME
            + IDLE_DECOY,
            "n.ivy": N_FRAME,
        },
        M_AND_N,
        [("frame.push", "m.ivy", "frame.idle", "n.ivy")],
        id="own_plain_after_the_included",
    ),
    pytest.param(
        {
            "m.ivy": _including(HELPER_MODULE, "n")
            + HELPER_BODY
            + IATE_IN_FRAME
            + HELPER_DECOY,
            "n.ivy": N_FRAME,
        },
        {},
        [("frame.push", "m.ivy", "helper", "m.ivy")],
        id="earlier_body_after_an_included_plain",
    ),
    pytest.param(
        {
            "m.ivy": IDLE_MODULE
            + PLAIN_FRAME
            + ONE_LINE_EMPTY
            + IATE_IN_FRAME
            + IDLE_DECOY
        },
        {},
        [
            ("frame.push", "m.ivy", "frame.idle", "m.ivy"),
            ("frame.push", "m.ivy", "idle", "m.ivy"),
        ],
        id="empty_on_another_bodys_line",
    ),
    pytest.param(
        {
            "m.ivy": IDLE_MODULE
            + PLAIN_FRAME
            + "class frame = {}\n\n"
            + IATE_IN_FRAME
            + IDLE_DECOY
        },
        {},
        [
            ("frame.push", "m.ivy", "frame.idle", "m.ivy"),
            ("frame.push", "m.ivy", "idle", "m.ivy"),
        ],
        id="empty_class_after_a_plain",
    ),
    pytest.param(
        {
            "m.ivy": IDLE_MODULE
            + PLAIN_FRAME
            + "extract frame = {\n    action other = {}\n}\n\n"
            + IATE_IN_FRAME
            + IDLE_DECOY
        },
        {},
        [
            ("frame.push", "m.ivy", "frame.idle", "m.ivy"),
            ("frame.push", "m.ivy", "idle", "m.ivy"),
        ],
        id="extract_after_a_plain",
    ),
    pytest.param(
        {
            "m.ivy": OTHER_MODULE
            + HOLDER
            + PLAIN_FRAME
            + "instance frame : holder\n\n"
            + IATE_IN_FRAME
            + OTHER_DECOY
        },
        {},
        [
            ("frame.push", "m.ivy", "frame.other", "m.ivy"),
            ("frame.push", "m.ivy", "other", "m.ivy"),
        ],
        id="instance_of_the_name_after_a_plain",
    ),
    pytest.param(
        {
            "m.ivy": OTHER_MODULE
            + HOLDER
            + PLAIN_FRAME
            + "instance frame(X:pos) : holder\n\n"
            + IATE_IN_FRAME
            + OTHER_DECOY
        },
        {},
        [
            ("frame.push", "m.ivy", "frame.other", "m.ivy"),
            ("frame.push", "m.ivy", "other", "m.ivy"),
        ],
        id="instance_of_the_name_with_parameters_after_a_plain",
    ),
    pytest.param(
        {
            "m.ivy": IDLE_MODULE
            + PLAIN_FRAME
            + "module frame = {\n    action other = {}\n}\n\n"
            + IATE_IN_FRAME
            + IDLE_DECOY
        },
        {},
        [
            ("frame.push", "m.ivy", "frame.idle", "m.ivy"),
            ("frame.push", "m.ivy", "idle", "m.ivy"),
        ],
        id="module_of_the_name_after_a_plain",
    ),
    pytest.param(
        {"m.ivy": IDLE_MODULE + MODULE_DECLARING + IATE_IN_FRAME + IDLE_DECOY},
        {},
        [
            ("frame.push", "m.ivy", "frame.idle", "m.ivy"),
            ("frame.push", "m.ivy", "idle", "m.ivy"),
        ],
        id="declared_by_a_modules_copy",
    ),
]

# A file of the copy's include closure that the build did not read (a library folder
# no stored rows were given for): read from the disk only when it names the object,
# and leaving the names undecided when it holds a declaration or a continuation of
# it, empty or not, or any header of it (``UNDECIDED``'s). Each: the protocol
# folder's files, the library folder's, and
# the edges the stored build would have guessed.
UNREAD = [
    pytest.param(
        {"m.ivy": _including(IDLE_MODULE, "libframe") + IATE_IN_FRAME + IDLE_DECOY},
        {"libframe.ivy": N_FRAME},
        [("frame.push", "m.ivy", "idle", "m.ivy")],
        id="the_only_plain",
    ),
    pytest.param(
        {
            "m.ivy": _including(HELPER_MODULE, "n", "libcont")
            + IATE_IN_FRAME
            + HELPER_DECOY,
            "n.ivy": N_FRAME,
        },
        {"libcont.ivy": "#lang ivy1.7\n\n" + HELPER_BODY},
        [("frame.push", "m.ivy", "helper", "m.ivy")],
        id="a_continuation_after_a_read_plain",
    ),
    pytest.param(
        {
            "m.ivy": _including(IDLE_MODULE, "n", "libreset")
            + IATE_IN_FRAME
            + IDLE_DECOY,
            "n.ivy": N_FRAME,
        },
        {"libreset.ivy": P_FRAME},
        [
            ("frame.push", "m.ivy", "frame.idle", "n.ivy"),
            ("frame.push", "m.ivy", "idle", "m.ivy"),
        ],
        id="a_plain_after_a_read_plain",
    ),
    pytest.param(
        {
            "m.ivy": _including(IDLE_MODULE, "n", "libempty")
            + IATE_IN_FRAME
            + IDLE_DECOY,
            "n.ivy": N_FRAME,
        },
        {"libempty.ivy": "#lang ivy1.7\n\n" + EMPTY_FRAME},
        [
            ("frame.push", "m.ivy", "frame.idle", "n.ivy"),
            ("frame.push", "m.ivy", "idle", "m.ivy"),
        ],
        id="an_empty_declaration_after_a_read_plain",
    ),
    pytest.param(
        {
            "m.ivy": _including(IDLE_MODULE, "n", "libline")
            + IATE_IN_FRAME
            + IDLE_DECOY,
            "n.ivy": N_FRAME,
        },
        {"libline.ivy": "#lang ivy1.7\n\n" + ONE_LINE_EMPTY},
        [
            ("frame.push", "m.ivy", "frame.idle", "n.ivy"),
            ("frame.push", "m.ivy", "idle", "m.ivy"),
        ],
        id="an_empty_one_on_another_bodys_line_after_a_read_plain",
    ),
    pytest.param(
        {
            "m.ivy": _including(IDLE_MODULE, "n", "libclass")
            + IATE_IN_FRAME
            + IDLE_DECOY,
            "n.ivy": N_FRAME,
        },
        {"libclass.ivy": "#lang ivy1.7\n\nclass frame = {}\n"},
        [
            ("frame.push", "m.ivy", "frame.idle", "n.ivy"),
            ("frame.push", "m.ivy", "idle", "m.ivy"),
        ],
        id="an_empty_class_after_a_read_plain",
    ),
    pytest.param(
        {"m.ivy": _including(IDLE_MODULE, "libmk") + IATE_IN_FRAME + IDLE_DECOY},
        {"libmk.ivy": "#lang ivy1.7\n\n" + MODULE_DECLARING},
        [("frame.push", "m.ivy", "idle", "m.ivy")],
        id="declared_by_a_modules_copy",
    ),
]


def _library_build(tmp_path: Path, files, library, stored_library: bool, resolve=None):
    """Write a protocol and a library folder; return the stored and the live CALLS.

    Args:
        tmp_path: The test's folder.
        files: The protocol folder's files.
        library: The library folder's files.
        stored_library: Whether the stored build is given the library's rows.
        resolve: The include resolver, when not the folders' own.

    Returns:
        The stored build's and the live build's edges (source, file, callee, file),
        both with each file's include closure as its File scope.
    """
    from ivy_lsp.core.parsing.symbols import IvySymbol
    from ivy_lsp.core.semantic.model_builder import build_semantic_model
    from tests.helpers.call_edges import folder_resolver, ivy_files_in, stored_rows

    root, lib = tmp_path / "proto", tmp_path / "lib"
    if not lib.exists():
        lib.mkdir()
    root.mkdir()
    write_texts(lib, library)
    write_texts(root, files)
    common = dict(
        root=str(root),
        find_files_fn=ivy_files_in(str(root)),
        include_resolver=resolve or folder_resolver(str(root), str(lib)),
    )
    library_files = (
        {
            path: (
                Path(path).read_text(),
                [IvySymbol.from_dict(d) for d in data.symbols],
            )
            for path, data in stored_rows(str(lib)).items()
        }
        if stored_library
        else None
    )
    stored = build_semantic_model(
        **common,
        precomputed_extractions=stored_rows(str(root), str(lib)),
        library_files=library_files,
    )
    live = build_semantic_model(**common)
    return (
        {(s, sf, d, df) for (s, sf), (d, df) in calls_of(stored)},
        {(s, sf, d, df) for (s, sf), (d, df) in calls_of(live)},
    )


def _into(edges: Set[Edge], name: str) -> Set[Edge]:
    """Return the edges of *edges* whose target's qualified name is *name*."""
    return {edge for edge in edges if edge[1][0] == name}


class TestACopyAndTheObjectsAroundIt:
    """Both builds give a copy's ``CALLS`` edge, whatever objects are around it.

    Inside a ``...`` continuation, Tier 1 gives the copy's rows the continuation's
    name, dotted, at the file's top level, with no row for the continuation; the
    stored build's copy step reads the continuation's body as a scope whose members
    are the rows declared in it, under the rest of their names, with the names it
    inherits from the object's plain declaration in the files Ivy merges with the
    copy's, so the copy's rows and the names written in its module read as Ivy
    reads them.
    """

    def test_the_variants_hold_what_they_replace(self):
        # A replace that matched nothing would make a fixture a copy of another: of
        # ``[instantiate_in_it]`` with one head on its line, or of a module calling
        # neither ``push`` nor ``idle``.
        assert HOLDING_A_CONTINUATION.count(OWN_CONTINUATION) == 1
        assert POP_IN_IT.count(POP) == POP_IN_AN_OBJECTS.count(POP) == 1
        assert IDLE_BESIDE_INSTANCE.count(CALLING_IDLE) == 1
        assert IDLE_BESIDE_INSTANCE_IN_AN_OBJECTS.count("instance tdata :") == 1
        assert (
            IDLE_MODULE.count(CALLING_IDLE)
            == HELPER_MODULE.count("call helper")
            == OTHER_MODULE.count("call other")
            == 1
        )
        assert _including(IDLE_MODULE, "n").count("include n\n") == 1
        assert _including(ARG_MODULE, "n").count("include n\n") == 1
        assert _including(IDLE_MODULE, "n", "p").count("include n\ninclude p\n") == 1
        assert INCLUDING_A_COPY.count("include n\n") == 1
        assert CONTINUED_AROUND.count("object g = { ...") == 1
        assert HOLDING_A_CALLING_CONTINUATION.count("call target(0)") == 1
        assert TWO_COPIES_BESIDE_TWO_CONTINUATIONS.count("instantiate arr(") == 2

    @pytest.mark.parametrize("source,start,names", DOTTED_AT_TOP_LEVEL)
    def test_tier_1_gives_the_copys_rows_dotted_at_the_top_level(
        self, tmp_path, source, start, names
    ):
        # The shape the stored build reads: no row for the continuation, and for
        # ``a``'s continuation no row under ``a``.
        path = str(tmp_path / "m.ivy")
        rows = extracted_files(tmp_path, {"m.ivy": source})[path][1].symbols
        line = _line(start, source)
        assert sorted(row.name for row in rows if row.range[0] == line) == names

    @pytest.mark.parametrize(
        "source,kept",
        [
            pytest.param(AN_AROUND, True, id="around"),
            pytest.param(CONTINUED_AROUND, False, id="around_in_a_continuation"),
        ],
    )
    def test_an_arounds_dots_open_no_continuation(self, tmp_path, source, kept):
        # The ``include`` line after ``g`` leaves undecided a copy in a continuation
        # it follows: the stored build keeps ``g.push``'s edge while the ``...``
        # inside the ``around`` opens no continuation, and drops it when ``g``'s own
        # header does. The live build reads the copy either way.
        root = write_texts(
            tmp_path, {"m.ivy": source, "n.ivy": "#lang ivy1.7\n\naction other = {}\n"}
        )
        edge = (("g.push", "m.ivy"), ("target", "m.ivy"))
        stored = calls_of(build_stored(root, {}))
        assert (edge in stored) is kept, stored
        assert edge in calls_of(build_live(root, {}))

    @pytest.mark.parametrize(
        "source",
        [pytest.param(UNCLOSED, id="unclosed"), pytest.param(UNNAMED, id="unnamed")],
    )
    def test_a_broken_continuation_is_read_without_error(
        self, monkeypatch, tmp_path, source
    ):
        # A file Tier 1 cannot read still reaches the copy step with a lower tier's
        # rows, and the copy line in its continuation makes the step lex it: a body
        # the text never closes ends at the text's end, and a header that names no
        # object holds no member. No lower tier gives the copy's own rows, so the
        # step reads no copy there.
        from ivy_lsp.core.parsing import reference_extraction
        from ivy_lsp.core.parsing.tiered_extractor import TieredExtractor

        lexed: List[str] = []
        real = reference_extraction.tokenize_ivy

        def spy(text, filename="<string>"):
            lexed.append(filename)
            return real(text, filename)

        monkeypatch.setattr(reference_extraction, "tokenize_ivy", spy)
        path = str(tmp_path / "m.ivy")
        result = TieredExtractor(resolve_callback=lambda name, _from: None).extract(
            source, path
        )
        assert result.tier_used > 1, "the file must reach the step below Tier 1"
        files = {path: (source, result.symbols)}
        assert reference_extraction.extract_copy_references(files) == []
        assert lexed == [path]

    def test_a_continuations_members_are_the_rows_named_with_it(self, tmp_path):
        # The module's own continuation ``y`` stands in the module's body, where the
        # lexer cannot name the object its header declares, and its copied ``idle``
        # row lies in ``frame``'s body, on the copy's line. The copy's reference
        # ``frame.push -> target`` survives it: ``y``'s header neither ends with
        # ``frame`` nor names it, so ``frame``'s inherited names stay decided, and
        # the copy is ``frame``'s own ``push`` row, read under the continuation's
        # name. The module's own continuation is read too, as Ivy names it,
        # ``y.idle``: its dotted row on the copy's line, under neither ``frame``
        # nor the copy.
        from ivy_lsp.core.parsing.reference_extraction import extract_copy_references

        rows = extracted_files(tmp_path, {"m.ivy": HOLDING_A_CALLING_CONTINUATION})
        files = {path: (text, result.symbols) for path, (text, result) in rows.items()}
        references = extract_copy_references(files)
        assert sorted((r.source_name, r.target_name) for r in references) == [
            ("frame.push", "target"),
            ("y.idle", "target"),
        ]

    @pytest.mark.parametrize("files,times", LEXED)
    def test_the_copy_step_lexes_a_file_only_for_a_line_that_may_make_a_copy(
        self, monkeypatch, tmp_path, files, times
    ):
        # Once per file at most, only when the file holds a ``...``, and only when a
        # line of it may make a copy, as ``DeclarationScopes`` lexes on first use.
        from ivy_lsp.core.parsing import reference_extraction

        lexed: List[str] = []
        real = reference_extraction.tokenize_ivy

        def spy(text, filename="<string>"):
            lexed.append(filename)
            return real(text, filename)

        monkeypatch.setattr(reference_extraction, "tokenize_ivy", spy)
        build_stored(write_texts(tmp_path, files), {})
        assert len(lexed) == times

    def test_a_continuation_is_read_only_around_a_copy(self, tmp_path):
        # Three continuations, two copies, both in ``frame``'s: only that body's
        # inherited names are read, once for both copies, so the include closure is
        # asked for once, for the copies' file.
        from ivy_lsp.core.parsing.reference_extraction import extract_copy_references

        rows = extracted_files(tmp_path, {"m.ivy": TWO_COPIES_BESIDE_TWO_CONTINUATIONS})
        files = {path: (text, result.symbols) for path, (text, result) in rows.items()}
        asked: List[str] = []

        def closure(path: str) -> frozenset:
            asked.append(os.path.basename(path))
            return frozenset({path})

        references = extract_copy_references(files, None, None, closure)
        assert [(r.source_name, r.target_name) for r in references] == [
            ("frame.push", "target"),
            ("frame.push", "target"),
        ]
        assert asked == ["m.ivy"]

    @pytest.mark.parametrize(
        "source,resolved",
        [
            pytest.param(INSTANTIATED_AT_TOP_LEVEL, [], id="no_continuation"),
            pytest.param(
                INSTANTIATED_IN_A_CONTINUATION, [("n", "m.ivy")], id="a_copy_in_one"
            ),
            pytest.param(
                INSTANTIATED_IN_A_CONTINUATION
                + "\nobject other = { ...\n    instantiate arr(pos,byte)\n}\n",
                [("n", "m.ivy")],
                id="two_copies_in_continuations",
            ),
        ],
    )
    def test_the_include_closure_is_built_only_when_read(
        self, tmp_path, source, resolved
    ):
        # A build given a File scope resolves an ``include`` line for the include
        # closure only for a copy in a continuation, once for the build: never for
        # a build whose files hold no ``...``.
        from ivy_lsp.core.semantic.model_builder import build_semantic_model
        from tests.helpers.call_edges import (
            file_scopes,
            folder_resolver,
            ivy_files_in,
            stored_rows,
        )

        root = write_texts(
            tmp_path,
            {
                "m.ivy": _including(source, "n"),
                "n.ivy": "#lang ivy1.7\n\naction other = {}\n",
            },
        )
        folder = folder_resolver(root)
        asked: List[Tuple[str, str]] = []

        def resolve(name: str, from_file: str):
            asked.append((name, os.path.basename(from_file)))
            return folder(name, from_file)

        build_semantic_model(
            root=root,
            find_files_fn=ivy_files_in(root),
            include_resolver=resolve,
            precomputed_extractions=stored_rows(root),
            scope_of=file_scopes(root, {}),
        )
        assert asked == resolved

    @pytest.mark.parametrize("source,action", AROUND_A_CONTINUATION)
    def test_both_builds_give_the_copys_calls_edge(self, tmp_path, source, action):
        root = write_texts(tmp_path, {"m.ivy": source})
        stored = calls_of(build_stored(root, {}))
        # Presence first: an equality alone passes when both builds give none.
        assert ((action, "m.ivy"), ("target", "m.ivy")) in stored
        live = calls_of(build_live(root, {}))
        assert _into(stored, "target") == _into(live, "target")

    @pytest.mark.parametrize("source,present,absent", CALLS_IN_A_CONTINUATION)
    def test_a_name_written_in_the_copy_resolves_as_ivy_reads_it(
        self, tmp_path, source, present, absent
    ):
        root = write_texts(tmp_path, {"m.ivy": source})
        stored = {(src, dst) for (src, _), (dst, _) in calls_of(build_stored(root, {}))}
        # Presence and absence first: the equality alone passes when both builds miss
        # the edge, and names no edge to a decoy.
        assert set(present) <= stored, stored
        assert not set(absent) & stored, stored
        live = {(src, dst) for (src, _), (dst, _) in calls_of(build_live(root, {}))}
        assert stored == live

    @pytest.mark.parametrize("files,scopes,present,absent", PLAIN_DECLARATIONS)
    def test_a_continuation_inherits_what_ivy_merges_before_it(
        self, tmp_path, files, scopes, present, absent
    ):
        root = write_texts(tmp_path, files)
        stored = {
            (src, src_file, dst, dst_file)
            for (src, src_file), (dst, dst_file) in calls_of(build_stored(root, scopes))
        }
        # Presence and absence first, as above; the files tell ``n``'s node apart.
        assert set(present) <= stored, stored
        assert not set(absent) & stored, stored
        live = {
            (src, src_file, dst, dst_file)
            for (src, src_file), (dst, dst_file) in calls_of(build_live(root, scopes))
        }
        assert stored == live

    @pytest.mark.parametrize("files,scopes,absent", UNDECIDED)
    def test_an_undecided_inheritance_gives_no_wrong_edge(
        self, tmp_path, files, scopes, absent
    ):
        root = write_texts(tmp_path, files)
        stored = {
            (src, src_file, dst, dst_file)
            for (src, src_file), (dst, dst_file) in calls_of(build_stored(root, scopes))
        }
        # No edge to a decoy or to a guessed member; a missing edge is allowed.
        assert not set(absent) & stored, stored
        live = {
            (src, src_file, dst, dst_file)
            for (src, src_file), (dst, dst_file) in calls_of(build_live(root, scopes))
        }
        assert stored <= live, stored - live

    def test_an_object_declared_in_a_library_file_is_read_there(self, tmp_path):
        # ``libframe``, a library file, declares ``frame`` plainly: the copy's call
        # is ``frame.idle``, which no node of the build is, and never the decoy's.
        source = _including(IDLE_MODULE, "libframe") + IATE_IN_FRAME + IDLE_DECOY
        stored, live = _library_build(
            tmp_path, {"m.ivy": source}, {"libframe.ivy": N_FRAME}, True
        )
        assert ("frame.push", "m.ivy", "target", "m.ivy") in stored
        assert ("frame.push", "m.ivy", "idle", "m.ivy") not in stored
        assert stored == live

    def test_a_library_file_is_read_by_its_real_path(self, tmp_path):
        # The library folder is reached through a link, so the build names its file
        # by the link while the resolver answers the real path, as an index build
        # whose protocol folder is a link does: still read, still exact.
        from tests.helpers.call_edges import folder_resolver

        (tmp_path / "real_lib").mkdir()
        (tmp_path / "lib").symlink_to(tmp_path / "real_lib")
        folders = folder_resolver(str(tmp_path / "proto"), str(tmp_path / "lib"))

        def resolve(name: str, from_file: str):
            found = folders(name, from_file)
            return os.path.realpath(found) if found else None

        source = _including(IDLE_MODULE, "libframe") + IATE_IN_FRAME + IDLE_DECOY
        stored, live = _library_build(
            tmp_path, {"m.ivy": source}, {"libframe.ivy": N_FRAME}, True, resolve
        )
        assert ("frame.push", "m.ivy", "target", "m.ivy") in stored
        assert ("frame.push", "m.ivy", "idle", "m.ivy") not in stored
        assert stored == live

    @pytest.mark.parametrize("files,library,absent", UNREAD)
    def test_an_unread_closure_file_gives_no_wrong_edge(
        self, tmp_path, files, library, absent
    ):
        stored, live = _library_build(tmp_path, files, library, False)
        # No edge to a decoy or to a guessed member; a missing edge is allowed.
        assert not set(absent) & stored, stored
        assert stored <= live, stored - live

    def test_an_unread_file_naming_only_other_objects_is_no_declaration(self, tmp_path):
        # ``a.frame`` is not the object, and ``frame_like`` is another name: the
        # names stay decided, and the copy's ``idle`` is the decoy's, as Ivy's.
        library = {
            "libnested.ivy": "#lang ivy1.7\n\nobject a = {\n    object frame = {\n"
            "        action idle = {}\n    }\n}\n\nobject frame_like = {}\n"
        }
        source = _including(IDLE_MODULE, "libnested") + IATE_IN_FRAME + IDLE_DECOY
        stored, live = _library_build(tmp_path, {"m.ivy": source}, library, False)
        assert ("frame.push", "m.ivy", "idle", "m.ivy") in stored
        assert stored == live

    def test_a_closure_file_that_does_not_open_leaves_the_names_undecided(
        self, tmp_path
    ):
        # A closure path the build did not read and the disk cannot give.
        from ivy_lsp.core.parsing.reference_extraction import extract_copy_references

        rows = extracted_files(tmp_path, {"m.ivy": INSTANTIATED_IN_A_CONTINUATION})
        files = {path: (text, result.symbols) for path, (text, result) in rows.items()}
        gone = os.path.normpath(str(tmp_path / "gone.ivy"))

        def calls(closure):
            references = extract_copy_references(files, None, None, closure)
            return [(r.source_name, r.target_name) for r in references]

        assert calls(lambda path: frozenset({path})) == [("frame.push", "target")]
        assert calls(lambda path: frozenset({path, gone})) == []

    @pytest.mark.parametrize(
        "library,lexed",
        [
            pytest.param(
                {"libother.ivy": "#lang ivy1.7\n\naction other = {}\n"},
                ["m.ivy"],
                id="not_naming_the_object",
            ),
            pytest.param(
                {"libother.ivy": "#lang ivy1.7\n\naction frame_like = {}\n"},
                ["libother.ivy", "m.ivy"],
                id="naming_it",
            ),
        ],
    )
    def test_an_unread_file_is_lexed_only_when_it_names_the_object(
        self, monkeypatch, tmp_path, library, lexed
    ):
        from ivy_lsp.core.parsing import reference_extraction

        seen: List[str] = []
        real = reference_extraction.tokenize_ivy

        def spy(text, filename="<string>"):
            seen.append(os.path.basename(filename))
            return real(text, filename)

        monkeypatch.setattr(reference_extraction, "tokenize_ivy", spy)
        source = _including(IDLE_MODULE, "libother") + IATE_IN_FRAME
        _library_build(tmp_path, {"m.ivy": source}, library, False)
        assert sorted(seen) == lexed

    @pytest.mark.parametrize(
        "n_source,n_masked",
        [
            pytest.param(N_FRAME, True, id="a_plain_declaration_is_read"),
            pytest.param(
                "#lang ivy1.7\n\n" + EMPTY_FRAME, False, id="an_empty_one_undecides"
            ),
        ],
    )
    def test_a_merged_file_is_masked_only_when_read(
        self, monkeypatch, tmp_path, n_source, n_masked
    ):
        # The copy step alone, on the three files' rows and the copy file's include
        # closure: the copy's file is masked to be read. ``p`` never names
        # ``frame``, so it is never masked. ``n``'s plain ``frame`` is read from its
        # masked text; its empty one leaves the names undecided from its raw text,
        # before it is masked.
        from ivy_lsp.core.parsing import reference_extraction

        texts = {
            "m.ivy": _including(IDLE_MODULE, "n", "p") + IATE_IN_FRAME,
            "n.ivy": n_source,
            "p.ivy": "#lang ivy1.7\n\naction other = {}\n",
        }
        rows = extracted_files(tmp_path, texts)
        files = {path: (text, result.symbols) for path, (text, result) in rows.items()}
        closure = frozenset(os.path.normpath(path) for path in files)
        masked: List[str] = []
        real = reference_extraction.mask_comments_and_native

        def spy(source: str) -> str:
            masked.append(source)
            return real(source)

        monkeypatch.setattr(reference_extraction, "mask_comments_and_native", spy)
        reference_extraction.extract_copy_references(
            files, None, None, lambda path: closure
        )
        assert texts["m.ivy"] in masked
        assert texts["p.ivy"] not in masked
        assert (texts["n.ivy"] in masked) is n_masked


def _text(*lines: str) -> str:
    """Return *lines* as a file's text, each line ended by a newline."""
    return "".join(line + "\n" for line in lines)


def _named_edges(edges: Set[Edge]) -> Set[Tuple[str, str]]:
    """Return each edge of *edges* as its source's and its callee's names."""
    return {(source, callee) for (source, _), (callee, _) in edges}


# A ``...`` continuation object written in a module's body. Each fixture is one file
# ``m.ivy``, written here line by line: a top part declaring ``target``; a module
# ``arr`` whose body continues ``y`` (``object y = { ...``), whose ``push`` calls
# ``target``; and a copy of it. A decoy is a top-level action of a name the
# continuation calls, which its call reaches only when Ivy's name is the decoy's.
CONT_TOP = _text(
    "#lang ivy1.7", "", "type pos", "type byte", "", "action target(c:byte) = {}", ""
)
CALLS_TARGET = (
    "        action push(c:rng) = {",
    "            call target(c)",
    "        }",
)
CALLS_HELPER = (
    "        action push(c:rng) = {",
    "            call helper;",
    "            call target(c)",
    "        }",
)
POP_LINES = ("    action pop(c:rng) = {", "        call target(c)", "    }")
CONTINUED_Y = _text(
    "module arr(dom,rng) = {", "    object y = { ...", *CALLS_TARGET, "    }", "}", ""
)
PLAIN_ARR = _text(
    "module arr(dom,rng) = {",
    "    action push(c:rng) = {",
    "        call target(c)",
    "    }",
    "}",
    "",
)
# A module ``base`` declaring ``y`` plainly with ``helper``, after a decoy ``helper``.
BASE = _text(
    "action helper = {}",
    "",
    "module base = {",
    "    object y = {",
    "        action helper = {}",
    "    }",
    "}",
    "",
)
COPY_A = "instance a : arr(pos,byte)"
COPY_TOP = "instantiate arr(pos,byte)"
OUTER_HEAD = ("module outer = {", "    object y = { ...")

# Each fixture, Ivy's ``CALLS`` edges (source, callee), all in ``m.ivy``, and the
# edges Ivy does not give that a continuation read as its level's plain object would
# (every child of the copy's ``y`` row a member).
IN_A_MODULES_BODY = [
    # The continuation copied by a top-level ``instantiate``, ``instance a``, an
    # ``instantiate`` inside a continuation or inside a plain object, and with its
    # ``...`` on the line after its ``{``: Ivy names its ``push`` ``y.push``.
    pytest.param(
        CONT_TOP + CONTINUED_Y + _text(COPY_TOP),
        [("y.push", "target")],
        [],
        id="cont_in_mod_iate_top",
    ),
    pytest.param(
        CONT_TOP + CONTINUED_Y + _text(COPY_A),
        [("y.push", "target")],
        [],
        id="cont_in_mod_inst_top",
    ),
    pytest.param(
        CONT_TOP + CONTINUED_Y + _text("object frame = { ...", "    " + COPY_TOP, "}"),
        [("y.push", "target")],
        [],
        id="cont_in_mod_iate_in_cont",
    ),
    pytest.param(
        CONT_TOP + CONTINUED_Y + _text("object frame = {", "    " + COPY_TOP, "}"),
        [("y.push", "target")],
        [],
        id="cont_in_mod_iate_in_plain",
    ),
    pytest.param(
        CONT_TOP
        + _text(
            "module arr(dom,rng) = {",
            "    object y = {",
            "        ...",
            *CALLS_TARGET,
            "    }",
            "}",
            "",
            COPY_A,
        ),
        [("y.push", "target")],
        [],
        id="newline_dots",
    ),
    # A copy inside a continuation inside ``module outer``, copied by ``instance o``
    # or a top-level ``instantiate``: ``y.push``, or ``y.t.push`` for ``instance t``.
    pytest.param(
        CONT_TOP
        + PLAIN_ARR
        + _text(
            *OUTER_HEAD, "        " + COPY_TOP, "    }", "}", "", "instance o : outer"
        ),
        [("y.push", "target")],
        [],
        id="iate_in_cont_in_outer",
    ),
    pytest.param(
        CONT_TOP
        + PLAIN_ARR
        + _text(
            *OUTER_HEAD,
            "        instance t : arr(pos,byte)",
            "    }",
            "}",
            "",
            "instance o : outer",
        ),
        [("y.t.push", "target")],
        [],
        id="inst_in_cont_in_outer",
    ),
    pytest.param(
        CONT_TOP
        + PLAIN_ARR
        + _text(
            *OUTER_HEAD, "        " + COPY_TOP, "    }", "}", "", "instantiate outer"
        ),
        [("y.push", "target")],
        [],
        id="iate_in_cont_in_outer_iate",
    ),
    # A sibling declared in the continuation's own body: ``y.idle``.
    pytest.param(
        CONT_TOP
        + _text(
            "module arr(dom,rng) = {",
            "    object y = { ...",
            "        action idle = {}",
            "        action push(c:rng) = {",
            "            call idle;",
            "            call target(c)",
            "        }",
            "    }",
            "}",
            "",
            COPY_A,
        ),
        [("y.push", "y.idle"), ("y.push", "target")],
        [],
        id="body_sibling",
    ),
    # Two continuations of ``y`` and no plain ``y``: each starts from no names, so
    # the second's ``idle`` is the decoy's.
    pytest.param(
        CONT_TOP
        + _text(
            "action idle = {}",
            "",
            "module arr(dom,rng) = {",
            "    object y = { ...",
            "        action idle = {}",
            "    }",
            "    object y = { ...",
            "        action push(c:rng) = {",
            "            call idle;",
            "            call target(c)",
            "        }",
            "    }",
            "}",
            "",
            COPY_A,
        ),
        [("y.push", "idle"), ("y.push", "target")],
        [],
        id="two_conts_no_plain",
    ),
    # A member of the module's own: the copy's ``a.helper``.
    pytest.param(
        CONT_TOP
        + _text(
            "module arr(dom,rng) = {",
            "    action helper = {}",
            "    object y = { ...",
            *CALLS_HELPER,
            "    }",
            "}",
            "",
            COPY_A,
        ),
        [("y.push", "a.helper"), ("y.push", "target")],
        [],
        id="module_member",
    ),
    # A top-level plain ``y`` with its own ``helper``, beside a top-level decoy: the
    # module's continuation inherits nothing from it.
    pytest.param(
        CONT_TOP
        + _text(
            "action helper = {}",
            "",
            "object y = {",
            "    action helper = {}",
            "}",
            "",
            "module arr(dom,rng) = {",
            "    object y = { ...",
            *CALLS_HELPER,
            "    }",
            "}",
            "",
            COPY_TOP,
        ),
        [("y.push", "helper"), ("y.push", "target")],
        [],
        id="global_y_decoy",
    ),
    # (A file-level continuation of ``y`` holding a copy of the module continuing it
    # is undecided: ``SAME_NAMED_NESTING_SHAPES``.)
    # The continuation beside an ordinary member of the module.
    pytest.param(
        CONT_TOP
        + _text(
            "module arr(dom,rng) = {",
            *POP_LINES,
            "    object y = { ...",
            *CALLS_TARGET,
            "    }",
            "}",
            "",
            COPY_A,
        ),
        [("a.pop", "target"), ("y.push", "target")],
        [],
        id="cont_and_member",
    ),
    # A plain ``y`` in the module, so the copy's ``a.y``; the continuation calls a
    # name only a later continuation, a later plain ``y`` or a later ``instantiate``
    # declares, which is the decoy's as Ivy reads it: Ivy's members of ``y`` are those
    # its parser has read before the continuation.
    pytest.param(
        CONT_TOP
        + _text(
            "action later = {}",
            "",
            "module arr(dom,rng) = {",
            "    object y = {",
            "        action helper = {}",
            "    }",
            "    object y = { ...",
            "        action push(c:rng) = {",
            "            call later;",
            "            call target(c)",
            "        }",
            "    }",
            "    object y = { ...",
            "        action later = {}",
            "    }",
            "}",
            "",
            COPY_A,
        ),
        [("a.y.push", "later"), ("a.y.push", "target")],
        [("a.y.push", "a.y.later")],
        id="later_cont_name",
    ),
    pytest.param(
        CONT_TOP
        + _text(
            "action helper = {}",
            "",
            "module arr(dom,rng) = {",
            "    object y = { ...",
            *CALLS_HELPER,
            "    }",
            "    object y = {",
            "        action helper = {}",
            "    }",
            "}",
            "",
            COPY_A,
        ),
        [("a.y.push", "helper"), ("a.y.push", "target")],
        [("a.y.push", "a.y.helper")],
        id="plain_after",
    ),
    pytest.param(
        CONT_TOP
        + BASE
        + _text(
            "module arr(dom,rng) = {",
            "    object y = { ...",
            *CALLS_HELPER,
            "    }",
            "    instantiate base",
            "}",
            "",
            COPY_A,
        ),
        [("a.y.push", "helper"), ("a.y.push", "target")],
        [("a.y.push", "a.y.helper")],
        id="base_iate_after",
    ),
    # Guards, where a reading of the continuation as its level's plain object gives
    # Ivy's edges too: a plain ``y`` in the module; a plain ``y`` before the
    # continuation, written or brought by ``instantiate base`` (the library's
    # ``sequence_iterator`` idiom); a module holding only a monitor.
    pytest.param(
        CONT_TOP
        + _text(
            "module arr(dom,rng) = {",
            "    object y = {",
            *CALLS_TARGET,
            "    }",
            "}",
            "",
            COPY_TOP,
        ),
        [("y.push", "target")],
        [],
        id="plain_in_mod_iate_top",
    ),
    pytest.param(
        CONT_TOP
        + _text(
            "module arr(dom,rng) = {",
            "    object y = {",
            *CALLS_TARGET,
            "    }",
            "}",
            "",
            COPY_A,
        ),
        [("a.y.push", "target")],
        [],
        id="plain_in_mod_inst_top",
    ),
    pytest.param(
        CONT_TOP
        + _text(
            "module arr(dom,rng) = {",
            "    object y = {",
            "        action helper = {}",
            "    }",
            "    object y = { ...",
            *CALLS_HELPER,
            "    }",
            "}",
            "",
            COPY_A,
        ),
        [("a.y.push", "a.y.helper"), ("a.y.push", "target")],
        [],
        id="inherit_from_mod_plain",
    ),
    pytest.param(
        CONT_TOP
        + BASE
        + _text(
            "module arr(dom,rng) = {",
            "    instantiate base",
            "    object y = { ...",
            *CALLS_HELPER,
            "    }",
            "}",
            "",
            COPY_A,
        ),
        [("a.y.push", "a.y.helper"), ("a.y.push", "target")],
        [],
        id="base_iate_before",
    ),
    pytest.param(
        CONT_TOP
        + BASE
        + _text(
            "module arr(dom,rng) = {",
            "    instantiate base",
            "    object y = { ...",
            *CALLS_HELPER,
            "    }",
            "}",
            "",
            COPY_TOP,
        ),
        [("y.push", "y.helper"), ("y.push", "target")],
        [],
        id="base_iate_before_top",
    ),
    pytest.param(
        CONT_TOP
        + _text(
            "action other = {}",
            "",
            "module m = {",
            "    after other {",
            "        call target(0)",
            "    }",
            "}",
            "",
            "instance a : m",
        ),
        [("other", "target")],
        [],
        id="monitor_only_module",
    ),
]

# Shapes whose continuation's members the text does not decide, each beside a member
# of the module's own (``pop``, so the copy is seen read) and a decoy the
# continuation's ``push`` calls: an ``include`` line in the module's body; a header
# there naming ``y`` that is no ``object y = {`` body (``class y``, ``instance y``,
# or a plain one no line of the level starts); an ``instantiate`` there before it
# of a module the build does not declare, or whose plain ``y`` is hidden so; a
# declaration the copy step does not name (``individual``) in the continuation's own
# body or in the plain ``y`` before it, or written where no line of its level starts
# (on its ``{ ...`` line, after another's body); and a ``y`` that a scope around the
# continuation's level declares (the module's plain ``y``, around ``o``'s
# continuation), whose rows Ivy may name under that scope. Last, the stored build's
# reading of a file-level continuation, beside a module continuing ``y``. Each: the
# files, and the last name part of the undecided action, which gives no edge on the
# stored build, while every other edge is Ivy's.
UNDECIDED_IN_A_MODULES_BODY = [
    pytest.param(
        {
            "m.ivy": CONT_TOP
            + _text(
                "action helper = {}",
                "",
                "module arr(dom,rng) = {",
                "    include n",
                *POP_LINES,
                "    object y = { ...",
                *CALLS_HELPER,
                "    }",
                "}",
                "",
                COPY_A,
            ),
            "n.ivy": _text("#lang ivy1.7", "", "action other = {}"),
        },
        "push",
        id="include_in_the_level",
    ),
    pytest.param(
        {
            "m.ivy": CONT_TOP
            + _text(
                "action helper = {}",
                "",
                "module arr(dom,rng) = {",
                *POP_LINES,
                "    class y = {",
                "        action helper = {}",
                "    }",
                "    object y = { ...",
                *CALLS_HELPER,
                "    }",
                "}",
                "",
                COPY_A,
            )
        },
        "push",
        id="class_header",
    ),
    pytest.param(
        {
            "m.ivy": CONT_TOP
            + _text(
                "action helper = {}",
                "",
                "module holder = {",
                "    action helper = {}",
                "}",
                "",
                "module arr(dom,rng) = {",
                *POP_LINES,
                "    instance y : holder",
                "    object y = { ...",
                *CALLS_HELPER,
                "    }",
                "}",
                "",
                COPY_A,
            )
        },
        "push",
        id="instance_header",
    ),
    pytest.param(
        {
            "m.ivy": CONT_TOP
            + _text(
                "action helper = {}",
                "",
                "module arr(dom,rng) = {",
                *POP_LINES,
                "    instantiate nowhere",
                "    object y = { ...",
                *CALLS_HELPER,
                "    }",
                "}",
                "",
                COPY_A,
            )
        },
        "push",
        id="undeclared_module_before",
    ),
    pytest.param(
        {
            "m.ivy": CONT_TOP
            + _text(
                "action helper = {}",
                "",
                "module arr(dom,rng) = {",
                *POP_LINES,
                "    object y = { ...",
                "        individual helper : bool",
                *CALLS_HELPER,
                "    }",
                "}",
                "",
                COPY_A,
            )
        },
        "push",
        id="unnamed_declaration_in_its_body",
    ),
    pytest.param(
        {
            "m.ivy": CONT_TOP
            + _text(
                "action helper = {}",
                "",
                "module arr(dom,rng) = {",
                *POP_LINES,
                "    object y = {",
                "        individual helper : bool",
                "    }",
                "    object y = { ...",
                *CALLS_HELPER,
                "    }",
                "}",
                "",
                COPY_A,
            )
        },
        "push",
        id="unnamed_declaration_in_the_plain_before",
    ),
    pytest.param(
        {
            "m.ivy": CONT_TOP
            + _text(
                "action helper = {}",
                "",
                "module arr(dom,rng) = {",
                *POP_LINES,
                "    object y = {",
                "        action helper = {}",
                "    }",
                "    object o = {",
                "        object y = { ...",
                "            action push(c:rng) = {",
                "                call helper;",
                "                call target(c)",
                "            }",
                "        }",
                "    }",
                "}",
                "",
                COPY_A,
            )
        },
        "push",
        id="declared_around_its_level",
    ),
    # A plain ``y`` written after another declaration's body on one line: the
    # lexer reads its header, no declaration of the level's lines does.
    pytest.param(
        {
            "m.ivy": CONT_TOP
            + _text(
                "action helper = {}",
                "",
                "module arr(dom,rng) = {",
                "    action pop(c:rng) = { call target(c) } object y = {"
                " action helper = {} }",
                "    object y = { ...",
                *CALLS_HELPER,
                "    }",
                "}",
                "",
                COPY_A,
            )
        },
        "push",
        id="a_plain_header_after_a_body_on_its_line",
    ),
    # The same in a module an ``instantiate`` before the continuation copies,
    # declared in a file whose code holds no ``...``, which is never lexed: every
    # mention of ``y`` at its level must be an ``object y = {`` header's.
    pytest.param(
        {
            "m.ivy": _text(
                "#lang ivy1.7",
                "",
                "include n",
                "",
                "type pos",
                "type byte",
                "",
                "action target(c:byte) = {}",
                "",
                "action helper = {}",
                "",
                "module arr(dom,rng) = {",
                *POP_LINES,
                "    instantiate base",
                "    object y = { ...",
                *CALLS_HELPER,
                "    }",
                "}",
                "",
                COPY_A,
            ),
            "n.ivy": _text(
                "#lang ivy1.7",
                "",
                "module base = {",
                "    action spare = {} object y = { action helper = {} }",
                "}",
            ),
        },
        "push",
        id="a_hidden_plain_in_an_unlexed_files_module_before",
    ),
    # A declaration on the continuation's own ``{ ...`` line, and a second one after
    # a declaration's body on one line: neither is one of its level's lines.
    pytest.param(
        {
            "m.ivy": CONT_TOP
            + _text(
                "action idle = {}",
                "",
                "module arr(dom,rng) = {",
                *POP_LINES,
                "    object y = { ... action idle = {}",
                "        action push(c:rng) = {",
                "            call idle;",
                "            call target(c)",
                "        }",
                "    }",
                "}",
                "",
                COPY_A,
            )
        },
        "push",
        id="a_declaration_on_its_header_line",
    ),
    pytest.param(
        {
            "m.ivy": CONT_TOP
            + _text(
                "action helper = {}",
                "",
                "module arr(dom,rng) = {",
                *POP_LINES,
                "    object y = { ...",
                "        action idle = {} action helper = {}",
                *CALLS_HELPER,
                "    }",
                "}",
                "",
                COPY_A,
            )
        },
        "push",
        id="two_declarations_on_one_line",
    ),
    # A file-level continuation of a plain ``y``, holding a copy whose ``go`` calls
    # ``push``, after a copy of a module continuing ``y``: that copy gives a row
    # ``y.push`` among ``y``'s, which is none of ``y``'s names (Ivy's ``go`` calls
    # the decoy). The module's header in its body leaves the file-level
    # continuation's inherited names undecided, as the copy step accounts for a
    # file-level continuation's names, so its copy gives no edge; the module's own
    # continuation is read.
    pytest.param(
        {
            "m.ivy": CONT_TOP
            + _text(
                "action push = {}",
                "",
                "object y = {",
                "    action helper = {}",
                "}",
                "",
                *CONTINUED_Y.splitlines(),
                COPY_TOP,
                "",
                "module m2 = {",
                "    action go = {",
                "        call push",
                "    }",
                "}",
                "",
                "object y = { ...",
                "    instantiate m2",
                "}",
            )
        },
        "go",
        id="a_copy_of_a_continuing_module_before_a_file_level_continuation",
    ),
]

# ``base_iate_before`` with ``base`` in an included file whose code holds no ``...``.
BASE_IN_AN_UNLEXED_FILE = {
    "m.ivy": _text(
        "#lang ivy1.7",
        "",
        "include n",
        "",
        "type pos",
        "type byte",
        "",
        "action target(c:byte) = {}",
        "",
        "action helper = {}",
        "",
        "module arr(dom,rng) = {",
        "    instantiate base",
        "    object y = { ...",
        *CALLS_HELPER,
        "    }",
        "}",
        "",
        COPY_A,
    ),
    "n.ivy": _text(
        "#lang ivy1.7",
        "",
        "module base = {",
        "    object y = {",
        "        action helper = {}",
        "    }",
        "}",
    ),
}

# More shapes whose continuation's members the text decides: a copy
# of a module not declaring ``y`` between the plain ``y`` and the continuation; a
# sibling an ``instantiate`` in the continuation brings in; a continuation inside
# the continuation, which declares no member; a plain ``y`` brought by a copy of a
# module in a file whose code holds no ``...``. Each: the files, and the last name
# part of the action whose edges the fixture is about; the stored build's edges are
# the live build's.
DECIDED_IN_A_MODULES_BODY = [
    pytest.param(
        {
            "m.ivy": CONT_TOP
            + _text(
                "action helper = {}",
                "",
                "module other = {",
                "    action spare = {}",
                "}",
                "",
                "module arr(dom,rng) = {",
                "    object y = {",
                "        action helper = {}",
                "    }",
                "    instantiate other",
                "    object y = { ...",
                *CALLS_HELPER,
                "    }",
                "}",
                "",
                COPY_A,
            )
        },
        "push",
        id="an_unrelated_copy_between",
    ),
    pytest.param(
        {
            "m.ivy": CONT_TOP
            + _text(
                "action helper = {}",
                "",
                "module arr(dom,rng) = {",
                "    action helper = {}",
                "    action push(c:rng) = {",
                "        call helper;",
                "        call target(c)",
                "    }",
                "}",
                "",
                *OUTER_HEAD,
                "        " + COPY_TOP,
                "    }",
                "}",
                "",
                "instance o : outer",
            )
        },
        "push",
        id="a_sibling_brought_by_instantiate",
    ),
    pytest.param(
        {
            "m.ivy": CONT_TOP
            + _text(
                "module arr(dom,rng) = {",
                "    object y = { ...",
                "        object z = { ...",
                "            action foo = {}",
                "        }",
                "        action push(c:rng) = {",
                "            call z.foo;",
                "            call target(c)",
                "        }",
                "    }",
                "}",
                "",
                COPY_A,
            )
        },
        "push",
        id="a_continuation_inside_it",
    ),
    pytest.param(
        BASE_IN_AN_UNLEXED_FILE,
        "push",
        id="a_plain_in_an_unlexed_files_module_before",
    ),
]

# A copy inside a file-level continuation of ``y`` of a module whose own body
# continues ``y``. The module's header ``object y = { ...`` leaves the file-level
# continuation's names undecided (the copy step's accounting of them), so
# the stored build reads no such copy: the copy's rows ``y.pop`` and ``y.push`` lie in
# that continuation's body, where they would read as its members ``pop`` and
# ``push``, while Ivy's parser declares them outside its dictionary of names. With a
# sibling, the module's ``pop`` calls ``push``, which only its continuation declares,
# beside a top-level decoy ``push`` after ``target``: Ivy's ``pop`` calls the decoy,
# and a read of the copy would give ``y.pop -> y.push``, which Ivy does not. At the
# top level the copy is read, and exact. Each: the text, Ivy's edges (source,
# callee, all in ``m.ivy``, as the live build gave them), and those the stored build
# leaves out.
SIBLING_HEAD = CONT_TOP + _text(
    "action push(c:byte) = {}",
    "",
    "module arr(dom,rng) = {",
    "    action pop(c:rng) = {",
    "        call push(c)",
    "    }",
    "    object y = { ...",
    *CALLS_TARGET,
    "    }",
    "}",
    "",
)
SAME_NAMED_NESTING_SHAPES = [
    pytest.param(
        CONT_TOP + CONTINUED_Y + _text("object y = { ...", "    " + COPY_TOP, "}"),
        [("y.push", "target")],
        [("y.push", "target")],
        id="same_named_nesting",
    ),
    pytest.param(
        SIBLING_HEAD + _text("object y = { ...", "    " + COPY_TOP, "}"),
        [("y.pop", "push"), ("y.push", "target")],
        [("y.pop", "push"), ("y.push", "target")],
        id="sibling_calls_push",
    ),
    pytest.param(
        SIBLING_HEAD + _text(COPY_TOP),
        [("pop", "push"), ("y.push", "target")],
        [],
        id="sibling_calls_push_top",
    ),
]

# Continuations nested in continuations and in section blocks, each one file
# ``m.ivy``. Each: the text, Ivy's edges (source, callee), as the live build gives
# them; those the stored build leaves out (an undecided shape's); and an edge Ivy
# does not give that a reading of the continuation as its level's plain object
# would, which must stay absent.
#
# A continuation of ``z`` inside a continuation of ``y`` that takes a plain ``y``'s
# dictionary of names, by alias, holding ``z``'s own (Ivy's ``foo`` is ``z``'s): its
# members are not in the level's text, so it is undecided, whether the plain ``z``
# stands in the plain ``y``, in a continuation between or comes by a copy there;
# nothing inside it gives an edge either (``nested_depth_three``: a continuation and
# a plain object inside it). ``nested_cont_no_plain_y``, with no plain ``y``, is the
# control: ``z`` starts afresh there, and the copy's line holds no row under ``y``,
# so it gives none either.
# Each undecided pin keeps a member of the module's own (``pop`` calling ``target``),
# so a copy the stored build stops reading cannot pass as undecided.
NESTED_Z_HEAD = (
    "action foo = {}",
    "",
    "module arr(dom,rng) = {",
    *POP_LINES,
    "    object y = {",
    "        object z = {",
    "            action foo = {}",
    "        }",
    "    }",
)
Z_PUSH = (
    "        object z = { ...",
    "            action push(c:rng) = {",
    "                call foo;",
    "                call target(c)",
    "            }",
    "        }",
)
NESTED_Z = NESTED_Z_HEAD + ("    object y = { ...", *Z_PUSH, "    }", "}", "")
# A section block (``specification``, ``private``, ``implementation``) keeps a
# dictionary of its own, which it hands to nothing outside it: the plain ``y`` in a
# section and the continuation outside, the continuation in a section and the plain
# ``y`` outside, the plain ``y`` in a section of a copied module, a copy in a section
# and the continuation outside. The continuation's ``helper`` is then the decoy's.
# Inside one section it is ``y``'s. Sections in sections are undecided.
SECTION_PUSH = (
    "    object y = { ...",
    "        action push(c:rng) = {",
    "            call helper;",
    "            call target(c)",
    "        }",
    "    }",
)
PLAIN_Y_HELPER = ("    object y = {", "        action helper = {}", "    }")


def _indented(lines) -> Tuple[str, ...]:
    """Return *lines* each indented four spaces more (into a section block)."""
    return tuple("    " + line for line in lines)


def _section(word: str, *lines: str) -> Tuple[str, ...]:
    """Return *lines* inside a section block opened by *word*, at a module's level."""
    return (f"    {word} {{", *_indented(lines), "    }")


def _module(*lines: str, copy: str = COPY_A) -> str:
    """Return ``CONT_TOP``, a decoy ``helper``, ``arr`` of body *lines*, a copy."""
    return CONT_TOP + _text(
        "action helper = {}", "", "module arr(dom,rng) = {", *lines, "}", "", copy
    )


BASE_IN_SECTION = (
    "module base = {",
    *_section("specification", *PLAIN_Y_HELPER),
    "}",
    "",
)
PLAIN_BASE = ("module base = {", *PLAIN_Y_HELPER, "}", "")
SECTION_LIVE = [("a.y.push", "helper"), ("a.y.push", "target")]
SECTION_WRONG = [("a.y.push", "a.y.helper")]
SECTION_INSIDE = [("a.y.push", "a.y.helper"), ("a.y.push", "target")]
NESTED_AND_SECTION_SHAPES = [
    pytest.param(
        CONT_TOP + _text(*NESTED_Z, COPY_A),
        [("a.pop", "target"), ("a.y.z.push", "a.y.z.foo"), ("a.y.z.push", "target")],
        [("a.y.z.push", "a.y.z.foo"), ("a.y.z.push", "target")],
        [("a.y.z.push", "foo")],
        id="nested_cont_inherits_plain_z_inst",
    ),
    pytest.param(
        CONT_TOP + _text(*NESTED_Z, COPY_TOP),
        [("pop", "target"), ("y.z.push", "target"), ("y.z.push", "y.z.foo")],
        [("y.z.push", "target"), ("y.z.push", "y.z.foo")],
        [("y.z.push", "foo")],
        id="nested_cont_inherits_plain_z_iate",
    ),
    pytest.param(
        CONT_TOP
        + _text(
            "action foo = {}",
            "",
            "module arr(dom,rng) = {",
            *POP_LINES,
            "    object y = {",
            "        action helper = {}",
            "    }",
            "    object y = { ...",
            "        object z = {",
            "            action foo = {}",
            "        }",
            "    }",
            "    object y = { ...",
            *Z_PUSH,
            "    }",
            "}",
            "",
            COPY_A,
        ),
        [("a.pop", "target"), ("a.y.z.push", "a.y.z.foo"), ("a.y.z.push", "target")],
        [("a.y.z.push", "a.y.z.foo"), ("a.y.z.push", "target")],
        [("a.y.z.push", "foo")],
        id="z_from_an_earlier_continuation",
    ),
    pytest.param(
        CONT_TOP
        + _text(
            "action foo = {}",
            "",
            "module arr(dom,rng) = {",
            "    object y = { ...",
            *Z_PUSH,
            "    }",
            "}",
            "",
            COPY_A,
        ),
        [("z.push", "foo"), ("z.push", "target")],
        [("z.push", "foo"), ("z.push", "target")],
        [],
        id="nested_cont_no_plain_y",
    ),
    pytest.param(
        CONT_TOP
        + _text(
            "action foo = {}",
            "",
            "module zz = {",
            "    object z = {",
            "        action foo = {}",
            "    }",
            "}",
            "",
            "module arr(dom,rng) = {",
            *POP_LINES,
            "    object y = {",
            "        instantiate zz",
            "    }",
            "    object y = { ...",
            *Z_PUSH,
            "    }",
            "}",
            "",
            COPY_A,
        ),
        [("a.pop", "target"), ("a.y.z.push", "a.y.z.foo"), ("a.y.z.push", "target")],
        [("a.y.z.push", "a.y.z.foo"), ("a.y.z.push", "target")],
        [("a.y.z.push", "foo")],
        id="plain_z_via_instantiate_in_plain_y",
    ),
    pytest.param(
        CONT_TOP
        + _text(
            *NESTED_Z_HEAD,
            "    object y = { ...",
            "        object z = { ...",
            "            object w = { ...",
            "                action push(c:rng) = {",
            "                    call foo;",
            "                    call target(c)",
            "                }",
            "            }",
            "            object v = {",
            "                action pull(c:rng) = {",
            "                    call foo;",
            "                    call target(c)",
            "                }",
            "            }",
            "        }",
            "    }",
            "}",
            "",
            COPY_A,
        ),
        [
            ("a.pop", "target"),
            ("a.y.z.v.pull", "a.y.z.foo"),
            ("a.y.z.v.pull", "target"),
            ("w.push", "a.y.z.foo"),
            ("w.push", "target"),
        ],
        [
            ("a.y.z.v.pull", "a.y.z.foo"),
            ("a.y.z.v.pull", "target"),
            ("w.push", "a.y.z.foo"),
            ("w.push", "target"),
        ],
        [],
        id="nested_depth_three",
    ),
    # A one-line plain ``y`` before the continuation (a declaration on a body's own
    # ``{`` line), and an ``isolate y`` or ``extract y`` header there: undecided.
    pytest.param(
        _module(*POP_LINES, "    object y = { action helper = {} }", *SECTION_PUSH),
        [("a.pop", "target"), ("a.y.push", "a.y.helper"), ("a.y.push", "target")],
        [("a.y.push", "a.y.helper"), ("a.y.push", "target")],
        [],
        id="one_line_plain_before",
    ),
    pytest.param(
        _module(
            *POP_LINES,
            "    isolate y = {",
            "        action helper = {}",
            "    }",
            *SECTION_PUSH,
        ),
        [("a.pop", "target"), ("a.y.push", "a.y.helper"), ("a.y.push", "target")],
        [("a.y.push", "a.y.helper"), ("a.y.push", "target")],
        [],
        id="isolate_header",
    ),
    pytest.param(
        _module(
            *POP_LINES,
            "    extract y = {",
            "        action helper = {}",
            "    }",
            *SECTION_PUSH,
        ),
        [("a.pop", "target"), ("a.y.push", "a.y.helper"), ("a.y.push", "target")],
        [("a.y.push", "a.y.helper"), ("a.y.push", "target")],
        [],
        id="extract_header",
    ),
    # A nested ``instance t : arr`` in ``outer``'s body, ``arr`` holding only a
    # continuation: the nested copy's row has no children, and is a copy as an
    # outermost one is.
    pytest.param(
        CONT_TOP
        + CONTINUED_Y
        + _text("module outer = {", "    instance t : arr(pos,byte)", "}", "")
        + _text("instance o : outer"),
        [("y.push", "target")],
        [],
        [],
        id="nested_instance_of_cont_only_module",
    ),
    pytest.param(
        _module(*_section("specification", *PLAIN_Y_HELPER), *SECTION_PUSH),
        SECTION_LIVE,
        [],
        SECTION_WRONG,
        id="plain_in_section",
    ),
    pytest.param(
        _module(*PLAIN_Y_HELPER, *_section("specification", *SECTION_PUSH)),
        SECTION_LIVE,
        [],
        SECTION_WRONG,
        id="cont_in_section",
    ),
    pytest.param(
        _module(*_section("specification", *PLAIN_Y_HELPER, *SECTION_PUSH)),
        SECTION_INSIDE,
        [],
        [],
        id="both_in_one_section",
    ),
    pytest.param(
        CONT_TOP
        + _text(
            "action helper = {}",
            "",
            *BASE_IN_SECTION,
            "module arr(dom,rng) = {",
            "    instantiate base",
            *SECTION_PUSH,
            "}",
            "",
            COPY_A,
        ),
        SECTION_LIVE,
        [],
        SECTION_WRONG,
        id="base_plain_in_section",
    ),
    pytest.param(
        _module(*_section("private", *PLAIN_Y_HELPER), *SECTION_PUSH),
        SECTION_LIVE,
        [],
        SECTION_WRONG,
        id="plain_in_private",
    ),
    pytest.param(
        _module(*_section("implementation", *PLAIN_Y_HELPER), *SECTION_PUSH),
        SECTION_LIVE,
        [],
        SECTION_WRONG,
        id="plain_in_implementation",
    ),
    pytest.param(
        CONT_TOP
        + _text(
            "action helper = {}",
            "",
            *PLAIN_BASE,
            "module arr(dom,rng) = {",
            *_section("specification", "    instantiate base"),
            *SECTION_PUSH,
            "}",
            "",
            COPY_A,
        ),
        SECTION_LIVE,
        [],
        SECTION_WRONG,
        id="copy_in_section_cont_outside",
    ),
    pytest.param(
        CONT_TOP
        + _text(
            "action helper = {}",
            "",
            *PLAIN_BASE,
            "module arr(dom,rng) = {",
            *_section("specification", "    instantiate base", *SECTION_PUSH),
            "}",
            "",
            COPY_A,
        ),
        SECTION_INSIDE,
        [],
        [],
        id="copy_and_cont_in_one_section",
    ),
    pytest.param(
        _module(
            *POP_LINES,
            *_section("specification", *_section("private", *PLAIN_Y_HELPER)),
            *SECTION_PUSH,
        ),
        [("a.pop", "target"), *SECTION_LIVE],
        SECTION_LIVE,
        [],
        id="nested_sections",
    ),
]
# More nested and sectioned shapes, Ivy's edges as the live build gives them.
# Undecided: a plain ``y`` that comes from ``instantiate base``, whose ``y`` holds a
# plain ``z``, and an inherited ``z`` continued in a section of the continuation.
# Exact, the wrong edge of a plain-object reading absent: a module-level copy in a
# same-named continuation beside a plain ``y`` (whose ``o.y.push`` the stored build
# leaves out), a copy in an inheriting continuation, and sections around copies and
# continuations, under ``#lang ivy1.8`` too. Exact: a plain ``y`` holding only a
# continued ``z``, a section in a continuation's body, and nested instances. Last, a
# monitor of an action named ``global`` at ``#lang ivy1.7``, where ``global`` is no
# keyword, so no ``global`` block.
MORE_NESTED_AND_SECTION_SHAPES = [
    pytest.param(
        _text(
            "#lang ivy1.7",
            "",
            "type pos",
            "type byte",
            "",
            "action target(c:byte) = {}",
            "",
            "action foo = {}",
            "",
            "module base = {",
            "    object y = {",
            "        object z = {",
            "            action foo = {}",
            "        }",
            "    }",
            "}",
            "",
            "module arr(dom,rng) = {",
            "    instantiate base",
            "    object y = { ...",
            "        object z = { ...",
            "            action push(c:rng) = {",
            "                call foo;",
            "                call target(c)",
            "            }",
            "        }",
            "    }",
            "}",
            "",
            "instance a : arr(pos,byte)",
        ),
        [("a.y.z.push", "a.y.z.foo"), ("a.y.z.push", "target")],
        [("a.y.z.push", "a.y.z.foo"), ("a.y.z.push", "target")],
        [],
        id="z_inherited_via_copy",
    ),
    pytest.param(
        _text(
            "#lang ivy1.7",
            "",
            "type pos",
            "type byte",
            "",
            "action target(c:byte) = {}",
            "",
            "action foo = {}",
            "",
            "module arr(dom,rng) = {",
            "    object y = {",
            "        object z = {",
            "            action foo = {}",
            "        }",
            "    }",
            "    object y = { ...",
            "        specification {",
            "            object z = { ...",
            "                action push(c:rng) = {",
            "                    call foo;",
            "                    call target(c)",
            "                }",
            "            }",
            "        }",
            "    }",
            "}",
            "",
            "instance a : arr(pos,byte)",
        ),
        [("a.y.z.push", "foo"), ("a.y.z.push", "target")],
        [("a.y.z.push", "foo"), ("a.y.z.push", "target")],
        [("a.y.z.push", "a.y.z.foo")],
        id="z_continued_in_a_section",
    ),
    pytest.param(
        _text(
            "#lang ivy1.7",
            "",
            "type pos",
            "type byte",
            "",
            "action target(c:byte) = {}",
            "",
            "action push(c:byte) = {}",
            "",
            "module arr(dom,rng) = {",
            "    action pop(c:rng) = {",
            "        call push(c)",
            "    }",
            "    object y = { ...",
            "        action push(c:rng) = {",
            "            call target(c)",
            "        }",
            "    }",
            "}",
            "",
            "module outer = {",
            "    object y = {",
            "        action helper = {}",
            "    }",
            "    object y = { ...",
            "        instantiate arr(pos,byte)",
            "    }",
            "}",
            "",
            "instance o : outer",
        ),
        [("o.y.pop", "push"), ("o.y.push", "target")],
        [("o.y.push", "target")],
        [("o.y.pop", "o.y.push")],
        id="module_level_same_named_nesting_with_plain",
    ),
    pytest.param(
        _text(
            "#lang ivy1.7",
            "",
            "type pos",
            "type byte",
            "",
            "action target(c:byte) = {}",
            "",
            "action foo = {}",
            "",
            "module zc = {",
            "    object z = { ...",
            "        action push = {",
            "            call foo;",
            "            call target(0)",
            "        }",
            "    }",
            "}",
            "",
            "module arr(dom,rng) = {",
            "    object y = {",
            "        object z = {",
            "            action foo = {}",
            "        }",
            "    }",
            "    object y = { ...",
            "        instantiate zc",
            "    }",
            "}",
            "",
            "instance a : arr(pos,byte)",
        ),
        [("a.y.z.push", "foo"), ("a.y.z.push", "target")],
        [],
        [("a.y.z.push", "a.y.z.foo")],
        id="copy_in_inheriting_cont",
    ),
    pytest.param(
        _text(
            "#lang ivy1.7",
            "",
            "type pos",
            "type byte",
            "",
            "action target(c:byte) = {}",
            "",
            "action helper = {}",
            "",
            "module base2 = {",
            "    object y = {",
            "        action helper = {}",
            "    }",
            "}",
            "",
            "module base = {",
            "    specification {",
            "        instantiate base2",
            "    }",
            "}",
            "",
            "module arr(dom,rng) = {",
            "    instantiate base",
            "    object y = { ...",
            "        action push(c:rng) = {",
            "            call helper;",
            "            call target(c)",
            "        }",
            "    }",
            "}",
            "",
            "instance a : arr(pos,byte)",
        ),
        [("a.y.push", "helper"), ("a.y.push", "target")],
        [],
        [("a.y.push", "a.y.helper")],
        id="transitive_copy_in_section",
    ),
    pytest.param(
        _text(
            "#lang ivy1.7",
            "",
            "type pos",
            "type byte",
            "",
            "action target(c:byte) = {}",
            "",
            "action helper = {}",
            "",
            "action later = {}",
            "",
            "module base = {",
            "    object y = {",
            "        action helper = {}",
            "    }",
            "    specification {",
            "        object y = { ...",
            "            action later = {}",
            "        }",
            "    }",
            "}",
            "",
            "module arr(dom,rng) = {",
            "    instantiate base",
            "    object y = { ...",
            "        action push(c:rng) = {",
            "            call later;",
            "            call target(c)",
            "        }",
            "    }",
            "}",
            "",
            "instance a : arr(pos,byte)",
        ),
        [("a.y.push", "later"), ("a.y.push", "target")],
        [],
        [("a.y.push", "a.y.later")],
        id="base_cont_in_section",
    ),
    pytest.param(
        _text(
            "#lang ivy1.7",
            "",
            "type pos",
            "type byte",
            "",
            "action target(c:byte) = {}",
            "",
            "action helper = {}",
            "",
            "module arr(dom,rng) = {",
            "    specification {",
            "        object y = {",
            "            action helper = {}",
            "        }",
            "    }",
            "    implementation {",
            "        object y = { ...",
            "            action push(c:rng) = {",
            "                call helper;",
            "                call target(c)",
            "            }",
            "        }",
            "    }",
            "}",
            "",
            "instance a : arr(pos,byte)",
        ),
        [("a.y.push", "helper"), ("a.y.push", "target")],
        [],
        [("a.y.push", "a.y.helper")],
        id="sibling_sections",
    ),
    pytest.param(
        _text(
            "#lang ivy1.7",
            "",
            "type pos",
            "type byte",
            "",
            "action target(c:byte) = {}",
            "",
            "action helper = {}",
            "",
            "module arr(dom,rng) = {",
            "    specification",
            "    {",
            "        object y = {",
            "            action helper = {}",
            "        }",
            "    }",
            "    object y = { ...",
            "        action push(c:rng) = {",
            "            call helper;",
            "            call target(c)",
            "        }",
            "    }",
            "}",
            "",
            "instance a : arr(pos,byte)",
        ),
        [("a.y.push", "helper"), ("a.y.push", "target")],
        [],
        [("a.y.push", "a.y.helper")],
        id="section_brace_next_line",
    ),
    pytest.param(
        _text(
            "#lang ivy1.7",
            "",
            "type pos",
            "type byte",
            "",
            "action target(c:byte) = {}",
            "",
            "action helper = {}",
            "",
            "module arr(dom,rng) = {",
            "    specification {",
            "        object y = {",
            "            action helper = {}",
            "        }",
            "    }",
            "    specification {",
            "        object y = { ...",
            "            action push(c:rng) = {",
            "                call helper;",
            "                call target(c)",
            "            }",
            "        }",
            "    }",
            "}",
            "",
            "instance a : arr(pos,byte)",
        ),
        [("a.y.push", "helper"), ("a.y.push", "target")],
        [],
        [("a.y.push", "a.y.helper")],
        id="two_spec_blocks",
    ),
    pytest.param(
        _text(
            "#lang ivy1.7",
            "",
            "type pos",
            "type byte",
            "",
            "action target(c:byte) = {}",
            "",
            "action helper = {}",
            "",
            "action later = {}",
            "",
            "module arr(dom,rng) = {",
            "    object y = {",
            "        action helper = {}",
            "    }",
            "    specification {",
            "        object y = { ...",
            "            action later = {}",
            "        }",
            "        object y = { ...",
            "            action push(c:rng) = {",
            "                call later;",
            "                call target(c)",
            "            }",
            "        }",
            "    }",
            "}",
            "",
            "instance a : arr(pos,byte)",
        ),
        [("a.y.push", "later"), ("a.y.push", "target")],
        [],
        [("a.y.push", "a.y.later")],
        id="two_conts_in_section",
    ),
    pytest.param(
        _text(
            "#lang ivy1.8",
            "",
            "type pos",
            "type byte",
            "",
            "action target(c:byte) = {}",
            "",
            "action helper = {}",
            "",
            "module arr(dom,rng) = {",
            "    specification {",
            "        object y = {",
            "            action helper = {}",
            "        }",
            "    }",
            "    object y = { ...",
            "        action push(c:rng) = {",
            "            call helper;",
            "            call target(c)",
            "        }",
            "    }",
            "}",
            "",
            "instance a : arr(pos,byte)",
        ),
        [("a.y.push", "helper"), ("a.y.push", "target")],
        [],
        [("a.y.push", "a.y.helper")],
        id="specification_at_lang_18",
    ),
    pytest.param(
        _text(
            "#lang ivy1.7",
            "",
            "type pos",
            "type byte",
            "",
            "action target(c:byte) = {}",
            "",
            "action foo = {}",
            "",
            "module arr(dom,rng) = {",
            "    object y = {",
            "        object z = { ...",
            "            action foo = {}",
            "        }",
            "    }",
            "    object y = { ...",
            "        object z = { ...",
            "            action push(c:rng) = {",
            "                call foo;",
            "                call target(c)",
            "            }",
            "        }",
            "    }",
            "}",
            "",
            "instance a : arr(pos,byte)",
        ),
        [("z.push", "foo"), ("z.push", "target")],
        [],
        [],
        id="plain_y_holds_only_cont_z",
    ),
    pytest.param(
        _text(
            "#lang ivy1.7",
            "",
            "type pos",
            "type byte",
            "",
            "action target(c:byte) = {}",
            "",
            "action foo = {}",
            "",
            "module arr(dom,rng) = {",
            "    object y = { ...",
            "        specification {",
            "            object z = {",
            "                action foo = {}",
            "            }",
            "        }",
            "        object z = { ...",
            "            action push(c:rng) = {",
            "                call foo;",
            "                call target(c)",
            "            }",
            "        }",
            "    }",
            "}",
            "",
            "instance a : arr(pos,byte)",
        ),
        [("y.z.push", "foo"), ("y.z.push", "target")],
        [],
        [],
        id="section_in_cont_body",
    ),
    pytest.param(
        _text(
            "#lang ivy1.7",
            "",
            "type pos",
            "type byte",
            "",
            "action target(c:byte) = {}",
            "",
            "module arr(dom,rng) = {",
            "    object y = { ...",
            "        action push(c:rng) = {",
            "            call target(c)",
            "        }",
            "    }",
            "}",
            "",
            "module outer = {",
            "    action pop = {",
            "        call target(0)",
            "    }",
            "    object f = {",
            "        instance t : arr(pos,byte)",
            "    }",
            "}",
            "",
            "instance o : outer",
        ),
        [("o.pop", "target"), ("y.push", "target")],
        [],
        [],
        id="nested_instance_in_plain_object",
    ),
    pytest.param(
        _text(
            "#lang ivy1.7",
            "",
            "type pos",
            "type byte",
            "",
            "action target(c:byte) = {}",
            "",
            "module arr(dom,rng) = {",
            "    object y = { ...",
            "        action push(c:rng) = {",
            "            call target(c)",
            "        }",
            "    }",
            "}",
            "",
            "module brr(dom,rng) = {",
            "    object q = { ...",
            "        action pull(c:rng) = {",
            "            call target(c)",
            "        }",
            "    }",
            "}",
            "",
            "module outer = {",
            "    instance t : arr(pos,byte)",
            "    instance u : brr(pos,byte)",
            "}",
            "",
            "instance o : outer",
        ),
        [("q.pull", "target"), ("y.push", "target")],
        [],
        [],
        id="two_nested_cont_modules",
    ),
    pytest.param(
        _text(
            "#lang ivy1.7",
            "",
            "type pos",
            "type byte",
            "",
            "action target(c:byte) = {}",
            "",
            "action helper = {}",
            "",
            "action global = {}",
            "",
            "module arr(dom,rng) = {",
            "    after global {",
            "        call target(0)",
            "    }",
            "    object y = {",
            "        action helper = {}",
            "    }",
            "    object y = { ...",
            "        action push(c:rng) = {",
            "            call helper;",
            "            call target(c)",
            "        }",
            "    }",
            "}",
            "",
            "instance a : arr(pos,byte)",
        ),
        [("a.y.push", "a.y.helper"), ("a.y.push", "target"), ("global", "target")],
        [],
        [],
        id="monitor_of_action_global_at_lang_17",
    ),
    # The ``global`` monitor with no ``#lang`` line (Ivy's default version, 1.7:
    # ``global`` is no keyword); the two undecided inherited-``z`` shapes with a
    # module-level ``pop`` (a kept edge).
    pytest.param(
        _text(
            "",
            "type pos",
            "type byte",
            "",
            "action target(c:byte) = {}",
            "",
            "action helper = {}",
            "",
            "action global = {}",
            "",
            "module arr(dom,rng) = {",
            "    after global {",
            "        call target(0)",
            "    }",
            "    object y = {",
            "        action helper = {}",
            "    }",
            "    object y = { ...",
            "        action push(c:rng) = {",
            "            call helper;",
            "            call target(c)",
            "        }",
            "    }",
            "}",
            "",
            "instance a : arr(pos,byte)",
        ),
        [("a.y.push", "a.y.helper"), ("a.y.push", "target"), ("global", "target")],
        [],
        [],
        id="monitor_of_action_global_no_lang",
    ),
    pytest.param(
        _text(
            "#lang ivy1.7",
            "",
            "type pos",
            "type byte",
            "",
            "action target(c:byte) = {}",
            "",
            "action foo = {}",
            "",
            "module base = {",
            "    object y = {",
            "        object z = {",
            "            action foo = {}",
            "        }",
            "    }",
            "}",
            "",
            "module arr(dom,rng) = {",
            "    action pop(c:rng) = {",
            "        call target(c)",
            "    }",
            "    instantiate base",
            "    object y = { ...",
            "        object z = { ...",
            "            action push(c:rng) = {",
            "                call foo;",
            "                call target(c)",
            "            }",
            "        }",
            "    }",
            "}",
            "",
            "instance a : arr(pos,byte)",
        ),
        [("a.pop", "target"), ("a.y.z.push", "a.y.z.foo"), ("a.y.z.push", "target")],
        [("a.y.z.push", "a.y.z.foo"), ("a.y.z.push", "target")],
        [],
        id="z_inherited_via_copy_with_pop",
    ),
    pytest.param(
        _text(
            "#lang ivy1.7",
            "",
            "type pos",
            "type byte",
            "",
            "action target(c:byte) = {}",
            "",
            "action foo = {}",
            "",
            "module arr(dom,rng) = {",
            "    action pop(c:rng) = {",
            "        call target(c)",
            "    }",
            "    object y = {",
            "        object z = {",
            "            action foo = {}",
            "        }",
            "    }",
            "    object y = { ...",
            "        specification {",
            "            object z = { ...",
            "                action push(c:rng) = {",
            "                    call foo;",
            "                    call target(c)",
            "                }",
            "            }",
            "        }",
            "    }",
            "}",
            "",
            "instance a : arr(pos,byte)",
        ),
        [("a.pop", "target"), ("a.y.z.push", "foo"), ("a.y.z.push", "target")],
        [("a.y.z.push", "foo"), ("a.y.z.push", "target")],
        [("a.y.z.push", "a.y.z.foo")],
        id="z_continued_in_a_section_with_pop",
    ),
    # The ``global`` monitor under ``#lang ivy1.8``: the engine lexes every file at
    # 1.7, whatever its ``#lang``, so ``global`` is no keyword there either.
    pytest.param(
        _text(
            "#lang ivy1.8",
            "",
            "type pos",
            "type byte",
            "",
            "action target(c:byte) = {}",
            "",
            "action helper = {}",
            "",
            "action global = {}",
            "",
            "module arr(dom,rng) = {",
            "    after global {",
            "        call target(0)",
            "    }",
            "    object y = {",
            "        action helper = {}",
            "    }",
            "    object y = { ...",
            "        action push(c:rng) = {",
            "            call helper;",
            "            call target(c)",
            "        }",
            "    }",
            "}",
            "",
            "instance a : arr(pos,byte)",
        ),
        [("a.y.push", "a.y.helper"), ("a.y.push", "target"), ("global", "target")],
        [],
        [],
        id="monitor_of_action_global_at_lang_18",
    ),
]

# The files the copy step lexes for a module-body continuation: the module's file
# once, shared with the copies' own reading of it, and never a file whose code holds
# no ``...`` (here the instance's, which includes the module's, or the file of a
# module copied before the continuation). Each: the files, the File scopes, the
# files lexed.
LEXED_FOR_A_MODULES_BODY = [
    pytest.param(
        BASE_IN_AN_UNLEXED_FILE,
        {},
        ["m.ivy"],
        id="a_module_before_it_in_an_unlexed_file",
    ),
    pytest.param(
        {"m.ivy": CONT_TOP + CONTINUED_Y + _text(COPY_TOP)},
        {},
        ["m.ivy"],
        id="instantiate",
    ),
    pytest.param(
        {"m.ivy": CONT_TOP + CONTINUED_Y + _text(COPY_A)},
        {},
        ["m.ivy"],
        id="instance",
    ),
    pytest.param(
        {
            "m.ivy": _text("#lang ivy1.7", "", "include n", "", COPY_A),
            "n.ivy": CONT_TOP + CONTINUED_Y,
        },
        M_AND_N,
        ["n.ivy"],
        id="the_modules_file_only",
    ),
]


def _ivy_library_text(name: str) -> str:
    """Return the text of Ivy's standard-library file *name*, as Ivy ships it."""
    import ivy

    return (Path(ivy.__file__).parent / "include" / "1.7" / name).read_text()


class TestAContinuationInAModulesBody:
    """A continuation in a module's body gives each copy Ivy's ``CALLS`` edges.

    Ivy's parser reads ``object y = { ...`` at a level of a module's body (the body,
    or a nested object's in it) as declaring no object: its body's names are
    ``y.<name>``, in its copy under the copy's name only when that level declares
    ``y`` plainly. A name written in it is ``y``'s member when its own body declares
    it, or a plain declaration of ``y`` read before it at its level does (an
    ``object y = {`` body, or a copy whose module declares ``y`` plainly), with the
    continuations of ``y`` between them; otherwise it resolves as any name written
    in the copy does. The stored build reads it so, from the copy line's rows and
    the module's text, or gives the continuation no edge where the text does not
    decide its members.
    """

    @pytest.mark.parametrize("source,live,wrong", IN_A_MODULES_BODY)
    def test_both_builds_give_ivys_edges(self, tmp_path, source, live, wrong):
        root = write_texts(tmp_path, {"m.ivy": source})
        # Ivy's edges first: a change in Ivy's reading of a fixture shows here.
        assert _named_edges(calls_of(build_live(root, {}))) == set(live)
        stored = _named_edges(calls_of(build_stored(root, {})))
        # No edge is read from a body Ivy has not parsed yet.
        if wrong:
            assert not set(wrong) & stored, stored
        assert stored == set(live)

    @pytest.mark.parametrize(
        "source,live,missing,wrong",
        NESTED_AND_SECTION_SHAPES + MORE_NESTED_AND_SECTION_SHAPES,
    )
    def test_a_nested_or_sectioned_shape_gives_ivys_edges_or_none(
        self, tmp_path, source, live, missing, wrong
    ):
        root = write_texts(tmp_path, {"m.ivy": source})
        assert _named_edges(calls_of(build_live(root, {}))) == set(live)
        stored = _named_edges(calls_of(build_stored(root, {})))
        # The wrong edge's absence means something only where the stored build keeps
        # an edge: an exact pin, or an undecided one with a kept member
        # (``z_continued_in_a_section_with_pop`` keeps ``a.pop``). In one that keeps
        # none (``z_continued_in_a_section``), it runs over an empty stored set, and
        # only the equality below says more.
        if wrong:
            assert not set(wrong) & stored, stored
        assert stored <= set(live), stored - set(live)
        assert stored == set(live) - set(missing)

    @pytest.mark.parametrize("files,action", DECIDED_IN_A_MODULES_BODY)
    def test_a_decided_continuation_gives_ivys_edges(self, tmp_path, files, action):
        root = write_texts(tmp_path, files)
        live = _named_edges(calls_of(build_live(root, {})))
        stored = _named_edges(calls_of(build_stored(root, {})))
        # Presence first: the equality alone passes when both builds give none.
        assert any(edge[0].rsplit(".", 1)[-1] == action for edge in live), live
        assert stored == live

    @pytest.mark.parametrize("files,action", UNDECIDED_IN_A_MODULES_BODY)
    def test_an_undecided_continuation_gives_no_wrong_edge(
        self, tmp_path, files, action
    ):
        root = write_texts(tmp_path, files)
        live = _named_edges(calls_of(build_live(root, {})))
        stored = _named_edges(calls_of(build_stored(root, {})))
        # The undecided continuation's *action* is the fixture's one action of that
        # name: its edges, by Ivy's names, are those the stored build leaves out;
        # the copy's other edges stay, so the copy is read.
        missing = {edge for edge in live if edge[0].rsplit(".", 1)[-1] == action}
        kept = live - missing
        assert missing, live
        assert kept, live
        assert stored == kept, (stored, live)

    @pytest.mark.parametrize("source,live,missing", SAME_NAMED_NESTING_SHAPES)
    def test_a_copy_in_a_same_named_continuation_gives_no_wrong_edge(
        self, tmp_path, source, live, missing
    ):
        root = write_texts(tmp_path, {"m.ivy": source})
        assert _named_edges(calls_of(build_live(root, {}))) == set(live)
        stored = _named_edges(calls_of(build_stored(root, {})))
        # No stored edge is one Ivy does not give; the missing ones are named.
        assert stored <= set(live), stored - set(live)
        assert stored == set(live) - set(missing)

    @pytest.mark.parametrize("files,scopes,lexed", LEXED_FOR_A_MODULES_BODY)
    def test_the_modules_file_is_lexed_once(
        self, monkeypatch, tmp_path, files, scopes, lexed
    ):
        from ivy_lsp.core.parsing import reference_extraction

        seen: List[str] = []
        real = reference_extraction.tokenize_ivy

        def spy(text, filename="<string>"):
            seen.append(os.path.basename(filename))
            return real(text, filename)

        monkeypatch.setattr(reference_extraction, "tokenize_ivy", spy)
        root = write_texts(tmp_path, files)
        stored = calls_of(build_stored(root, scopes))
        assert sorted(seen) == lexed
        # The continuation is read: its edge, as Ivy names it, is the stored one.
        live = calls_of(build_live(root, scopes))
        assert _into(stored, "target"), stored
        assert _into(stored, "target") == _into(live, "target")

    def test_the_librarys_sequence_iterator_gives_no_wrong_edge(self, tmp_path):
        # Ivy's own ``order.ivy``, as a library file the stored build reads module
        # declarations from: ``iterable`` copies ``sequence_iterator``, which
        # instantiates ``order_iterator`` (declaring ``spec`` and ``impl`` plainly)
        # and then continues both with ``{`` newline ``...`` bodies of monitors and
        # ``implement``s. No stored edge is one Ivy does not give, and the
        # iterator copy's edges are Ivy's. The record is what both builds give
        # (``implement next``'s calls of the range's ``is_max`` and ``next``, of the
        # iterator's ``create`` and ``end``; ``implement prev``'s of ``prev`` and
        # ``create``).
        source = _text(
            "#lang ivy1.7", "", "include liborder", "", "instance pid : iterable"
        )
        stored, live = _library_build(
            tmp_path,
            {"m.ivy": source},
            {"liborder.ivy": _ivy_library_text("order.ivy")},
            True,
        )
        record = {
            ("pid.iter.next", "m.ivy", callee, "m.ivy")
            for callee in ("pid.is_max", "pid.iter.create", "pid.iter.end", "pid.next")
        } | {
            ("pid.iter.prev", "m.ivy", callee, "m.ivy")
            for callee in ("pid.iter.create", "pid.prev")
        }
        assert live == record
        assert stored <= live, stored - live
        assert stored == record


# A dotted copy written in a module's body: ``instance w.d : inner(rng)`` in a module
# ``arr``, whose ``push`` calls ``target``. Each fixture is one file ``m.ivy``: the
# top part declaring ``target``, the module ``inner``, the objects and modules below
# and the copies of ``arr``. Ivy expands the dotted copy, in each copy of ``arr``,
# under the object its name resolves to there: a module parameter's argument, else
# the innermost scope around it declaring ``w`` (the copy's own ``w``, an enclosing
# object's), else ``w`` as written.


def _inner_module(then: str = "") -> str:
    """Return a module ``inner(r)`` whose ``push`` calls ``target``, then *then*."""
    calls = ["        call target(c)"]
    if then:
        calls = ["        call target(c);", f"        call {then}"]
    return _text(
        "module inner(r) = {", "    action push(c:r) = {", *calls, "    }", "}", ""
    )


POPPING_INNER2 = _text(
    "module inner2(r) = {",
    "    action pop(c:r) = {",
    "        call target(c)",
    "    }",
    "}",
    "",
)
OBJECT_W = _text("object w = {", "    action idle = {}", "}", "")
# ``w`` declaring ``d`` plainly, whose ``other`` calls ``target``.
OBJECT_W_HOLDING_D = _text(
    "object w = {",
    "    action idle = {}",
    "    object d = {",
    "        action other = {",
    "            call target(0)",
    "        }",
    "    }",
    "}",
    "",
)
OBJECT_W_HOLDING_X = _text(
    "object w = {",
    "    action idle = {}",
    "    object x = {",
    "        action idle4 = {}",
    "    }",
    "}",
    "",
)
ARR_WRITING_W_D = _text(
    "module arr(dom,rng) = {", "    instance w.d : inner(rng)", "}", ""
)
ARR_DECLARING_ITS_OWN_W = _text(
    "module arr(dom,rng) = {",
    "    object w = {",
    "        action idle3 = {}",
    "    }",
    "    instance w.d : inner(rng)",
    "}",
    "",
)
ARR_WRITING_W_D_IN_AN_OBJECT = _text(
    "module arr(dom,rng) = {",
    "    object o = {",
    "        instance w.d : inner(rng)",
    "    }",
    "}",
    "",
)
ARR_WRITING_W_D_BESIDE_HELPER = _text(
    "module arr(dom,rng) = {",
    "    action helper = {}",
    "    instance w.d : inner(rng)",
    "}",
    "",
)
ARR_WRITING_W_X_D = _text(
    "module arr(dom,rng) = {", "    instance w.x.d : inner(rng)", "}", ""
)
ARR_WRITING_DOM_D = _text(
    "module arr(dom,rng) = {", "    instance dom.d : inner(rng)", "}", ""
)
BRR_WRITING_W_D = _text(
    "module brr(dom,rng) = {", "    instance w.d : inner(rng)", "}", ""
)
BRR_WRITING_W_D_OF_INNER2 = _text(
    "module brr(dom,rng) = {", "    instance w.d : inner2(rng)", "}", ""
)
COPY_TDATA = "instance tdata : arr(pos,byte)"
COPY_T2 = "instance t2 : arr(pos,byte)"
COPY_BRR = "instantiate brr(pos,byte)"
SPARE_AFTER = _text("", "object spare = { ...", "    action idle2 = {}", "}")
DOTTED_HEAD = CONT_TOP + _inner_module()
# A module ``inner`` whose one member is a ``...`` continuation of ``y``: Tier 1 gives
# a dotted copy of it an object row with no child, and ``y.push`` beside it.
INNER_CONTINUING_Y = _text(
    "module inner(r) = {",
    "    object y = { ...",
    "        action push(c:r) = {",
    "            call target(c)",
    "        }",
    "    }",
    "}",
    "",
)
# A module ``helper`` whose ``hpush`` calls ``target``, instantiated by ``inner``, with
# or without a ``type`` line, which leaves ``inner``'s declared names undecided.
PUSHING_HELPER = _text(
    "module helper(r) = {",
    "    action hpush(c:r) = {",
    "        call target(c)",
    "    }",
    "}",
    "",
)
INNER_INSTANTIATING_HELPER = _text(
    "module inner(r) = {",
    "    action push(c:r) = {",
    "        call target(c)",
    "    }",
    "    instantiate helper(r)",
    "}",
    "",
)
INNER_WITH_A_TYPE_INSTANTIATING_HELPER = _text(
    "module inner(r) = {",
    "    type t",
    "    action push(c:r) = {",
    "        call target(c)",
    "    }",
    "    instantiate helper(r)",
    "}",
    "",
)

# Each fixture, Ivy's ``CALLS`` edges (source, callee), all in ``m.ivy``; the edges
# Ivy does not give that reading the dotted copy with its object's other members in
# scope would give; and the number of nodes of the calling ``push``, one for each
# line a copy writing it sits on.
DOTTED_IN_A_MODULES_BODY = [
    # One copy of ``arr``: by ``instantiate`` at top level, before a continuation,
    # in an object and in a continuation, and by ``instance``. Ivy names its
    # ``push`` ``w.d.push``: ``w`` is the top-level object.
    pytest.param(
        DOTTED_HEAD + OBJECT_W + ARR_WRITING_W_D + _text(COPY_TOP),
        [("w.d.push", "target")],
        [],
        1,
        id="a_bare_instantiate_at_top_level",
    ),
    pytest.param(
        DOTTED_HEAD + OBJECT_W + ARR_WRITING_W_D + _text(COPY_TOP) + SPARE_AFTER,
        [("w.d.push", "target")],
        [],
        1,
        id="a_bare_instantiate_before_a_continuation",
    ),
    pytest.param(
        DOTTED_HEAD
        + OBJECT_W
        + ARR_WRITING_W_D
        + _text("object z = {", "    " + COPY_TOP, "}"),
        [("w.d.push", "target")],
        [],
        1,
        id="a_bare_instantiate_in_an_object",
    ),
    pytest.param(
        DOTTED_HEAD
        + OBJECT_W
        + ARR_WRITING_W_D
        + _text("object spare = { ...", "    " + COPY_TOP, "}"),
        [("w.d.push", "target")],
        [],
        1,
        id="a_bare_instantiate_in_a_continuation",
    ),
    pytest.param(
        DOTTED_HEAD + OBJECT_W + ARR_WRITING_W_D + _text(COPY_TDATA),
        [("w.d.push", "target")],
        [],
        1,
        id="an_instance_at_top_level",
    ),
    # Two copies writing ``w.d``, of one module or of two: Ivy gives each its own
    # ``w.d.push`` node, on its own line. Tier 1 gives the second copy's members as
    # children of the first copy's ``w.d`` row, on the second copy's line.
    pytest.param(
        DOTTED_HEAD + OBJECT_W + ARR_WRITING_W_D + _text(COPY_TOP, COPY_T2),
        [("w.d.push", "target")],
        [],
        2,
        id="two_copies_write_one_object",
    ),
    pytest.param(
        DOTTED_HEAD + OBJECT_W + ARR_WRITING_W_D + _text(COPY_TDATA, COPY_T2),
        [("w.d.push", "target")],
        [],
        2,
        id="two_instances_write_one_object",
    ),
    pytest.param(
        DOTTED_HEAD
        + OBJECT_W
        + ARR_WRITING_W_D
        + BRR_WRITING_W_D
        + _text(COPY_TOP, COPY_BRR),
        [("w.d.push", "target")],
        [],
        2,
        id="two_modules_write_one_object",
    ),
    # ``arr`` declares its own ``w``: in ``tdata``'s copy the name resolves to
    # ``tdata.w``; an ``instantiate``'s copy declares that ``w`` at top level, so
    # the copy is under the top-level ``w``.
    pytest.param(
        DOTTED_HEAD + OBJECT_W + ARR_DECLARING_ITS_OWN_W + _text(COPY_TDATA),
        [("tdata.w.d.push", "target")],
        [],
        1,
        id="the_module_declares_its_own_w",
    ),
    pytest.param(
        DOTTED_HEAD + OBJECT_W + ARR_DECLARING_ITS_OWN_W + _text(COPY_TOP),
        [("w.d.push", "target")],
        [],
        1,
        id="the_module_declares_its_own_w_instantiated",
    ),
    # No object ``w`` declared, or one declared after the copy: Ivy names the copy
    # ``w.d`` as written.
    pytest.param(
        DOTTED_HEAD + ARR_WRITING_W_D + _text(COPY_TDATA),
        [("w.d.push", "target")],
        [],
        1,
        id="no_object_w_and_an_instance",
    ),
    pytest.param(
        DOTTED_HEAD + ARR_WRITING_W_D + _text("object z = {", "    " + COPY_TOP, "}"),
        [("w.d.push", "target")],
        [],
        1,
        id="no_object_w_and_a_bare_instantiate_in_an_object",
    ),
    pytest.param(
        DOTTED_HEAD + ARR_WRITING_W_D + _text(COPY_TOP, "") + OBJECT_W,
        [("w.d.push", "target")],
        [],
        1,
        id="w_declared_after_the_copy",
    ),
    # The dotted copy written in an object of ``arr``'s body, and a three-part name.
    pytest.param(
        DOTTED_HEAD + OBJECT_W + ARR_WRITING_W_D_IN_AN_OBJECT + _text(COPY_TDATA),
        [("w.d.push", "target")],
        [],
        1,
        id="written_in_an_object_of_the_modules_body",
    ),
    pytest.param(
        DOTTED_HEAD + OBJECT_W_HOLDING_X + ARR_WRITING_W_X_D + _text(COPY_TOP),
        [("w.x.d.push", "target")],
        [],
        1,
        id="a_three_part_name",
    ),
    # ``w`` declares ``d`` plainly, before the copy or after it: the plain ``d``'s
    # ``other`` and the copy's ``push`` are both ``w.d``'s, each with its own edge.
    pytest.param(
        DOTTED_HEAD + OBJECT_W_HOLDING_D + ARR_WRITING_W_D + _text(COPY_TOP),
        [("w.d.other", "target"), ("w.d.push", "target")],
        [],
        1,
        id="a_plain_member_shares_the_name",
    ),
    pytest.param(
        DOTTED_HEAD + ARR_WRITING_W_D + _text(COPY_TOP, "") + OBJECT_W_HOLDING_D,
        [("w.d.other", "target"), ("w.d.push", "target")],
        [],
        1,
        id="a_plain_member_shares_the_name_after_the_copy",
    ),
    # A name written in the dotted copy resolves through the copy's own members,
    # then the scopes of the copy of ``arr`` that writes it: ``helper`` is
    # ``tdata.helper`` in ``tdata``'s copy, ``helper`` in an ``instantiate``'s.
    pytest.param(
        CONT_TOP
        + _inner_module("helper")
        + OBJECT_W
        + ARR_WRITING_W_D_BESIDE_HELPER
        + _text(COPY_TDATA),
        [("w.d.push", "target"), ("w.d.push", "tdata.helper")],
        [],
        1,
        id="a_module_member_called_in_an_instance",
    ),
    pytest.param(
        CONT_TOP
        + _inner_module("helper")
        + OBJECT_W
        + ARR_WRITING_W_D_BESIDE_HELPER
        + _text(COPY_TOP),
        [("w.d.push", "helper"), ("w.d.push", "target")],
        [],
        1,
        id="a_module_member_called_in_a_bare_instantiate",
    ),
    # The object's other members are never the copy's: ``w``'s own ``idle``, the
    # plain ``d``'s ``other``, and the ``pop`` another module's copy writes under
    # ``w.d`` are not what ``idle``, ``other`` or ``pop`` written in ``inner`` name.
    pytest.param(
        CONT_TOP + _inner_module("idle") + OBJECT_W + ARR_WRITING_W_D + _text(COPY_TOP),
        [("w.d.push", "target")],
        [("w.d.push", "w.idle")],
        1,
        id="the_objects_own_member_is_not_called_instantiated",
    ),
    pytest.param(
        CONT_TOP
        + _inner_module("idle")
        + OBJECT_W
        + ARR_WRITING_W_D
        + _text(COPY_TDATA),
        [("w.d.push", "target")],
        [("w.d.push", "w.idle")],
        1,
        id="the_objects_own_member_is_not_called",
    ),
    pytest.param(
        CONT_TOP
        + _inner_module("other")
        + OBJECT_W_HOLDING_D
        + ARR_WRITING_W_D
        + _text(COPY_TOP),
        [("w.d.other", "target"), ("w.d.push", "target")],
        [("w.d.push", "w.d.other")],
        1,
        id="a_plain_members_action_is_not_called",
    ),
    pytest.param(
        CONT_TOP
        + _inner_module("pop")
        + POPPING_INNER2
        + OBJECT_W
        + ARR_WRITING_W_D
        + BRR_WRITING_W_D_OF_INNER2
        + _text(COPY_TOP, COPY_BRR),
        [("w.d.pop", "target"), ("w.d.push", "target")],
        [("w.d.push", "pop"), ("w.d.push", "w.d.pop")],
        1,
        id="another_modules_copy_is_not_called",
    ),
    # A module parameter as the first part: the copy is under the argument, ``w``.
    pytest.param(
        DOTTED_HEAD + OBJECT_W + ARR_WRITING_DOM_D + _text("instantiate arr(w,byte)"),
        [("w.d.push", "target")],
        [],
        1,
        id="a_module_parameter_names_the_object_instantiated",
    ),
    pytest.param(
        DOTTED_HEAD
        + OBJECT_W
        + ARR_WRITING_DOM_D
        + _text("instance tdata : arr(w,byte)"),
        [("w.d.push", "target")],
        [],
        1,
        id="a_module_parameter_names_the_object",
    ),
    # An object ``z`` around the copy declares its own ``w``: the copy is ``z.w``'s.
    pytest.param(
        DOTTED_HEAD
        + OBJECT_W
        + ARR_WRITING_W_D
        + _text(
            "object z = {",
            "    object w = {",
            "        action idle5 = {}",
            "    }",
            "    " + COPY_TOP,
            "}",
        ),
        [("z.w.d.push", "target")],
        [],
        1,
        id="an_enclosing_object_declares_its_own_w",
    ),
    # A dotted copy of a module whose members are a continuation's: the copy's line
    # holds no child of the ``w.d`` row, but a dotted row beside it, so the copy is
    # read with no rows of its own and the continuation is read as Ivy names it.
    pytest.param(
        CONT_TOP + INNER_CONTINUING_Y + ARR_WRITING_W_D + _text(COPY_TOP),
        [("y.push", "target")],
        [],
        1,
        id="a_continuing_module_with_no_object_w_instantiated",
    ),
    pytest.param(
        CONT_TOP + INNER_CONTINUING_Y + ARR_WRITING_W_D + _text(COPY_TDATA),
        [("y.push", "target")],
        [],
        1,
        id="a_continuing_module_with_no_object_w",
    ),
    pytest.param(
        CONT_TOP + INNER_CONTINUING_Y + OBJECT_W + ARR_WRITING_W_D + _text(COPY_TOP),
        [("y.push", "target")],
        [],
        1,
        id="a_continuing_module_instantiated",
    ),
    pytest.param(
        CONT_TOP + INNER_CONTINUING_Y + OBJECT_W + ARR_WRITING_W_D + _text(COPY_TDATA),
        [("y.push", "target")],
        [],
        1,
        id="a_continuing_module_in_an_instance",
    ),
    # A dotted copy whose module instantiates ``helper``: ``helper``'s members are the
    # copy's own, as ``inner`` declares them at its level through that line. With no
    # object ``w``, the copy's own rows hold Tier 1's row named ``w.d``, read as a
    # nested copy whose row the copy holds, whether or not ``inner``'s declared names
    # are decided.
    pytest.param(
        CONT_TOP
        + PUSHING_HELPER
        + INNER_INSTANTIATING_HELPER
        + OBJECT_W
        + ARR_WRITING_W_D
        + _text(COPY_TOP),
        [("w.d.hpush", "target"), ("w.d.push", "target")],
        [],
        1,
        id="the_copied_module_instantiates_a_helper",
    ),
    pytest.param(
        CONT_TOP
        + PUSHING_HELPER
        + INNER_INSTANTIATING_HELPER
        + ARR_WRITING_W_D
        + _text(COPY_TOP),
        [("w.d.hpush", "target"), ("w.d.push", "target")],
        [],
        1,
        id="the_copied_module_instantiates_a_helper_with_no_object_w",
    ),
    pytest.param(
        CONT_TOP
        + PUSHING_HELPER
        + INNER_WITH_A_TYPE_INSTANTIATING_HELPER
        + ARR_WRITING_W_D
        + _text(COPY_TOP),
        [("w.d.hpush", "target"), ("w.d.push", "target")],
        [],
        1,
        id="the_copied_module_with_undecided_names_instantiates_a_helper_with_no_w",
    ),
]

# Dotted copies of two modules written under one name, ``w.d``: ``inner``'s ``push``
# calls ``target`` and then ``pop``, ``inner2``'s ``pop`` calls ``target``. Inside one
# outermost copy, Tier 1 gives both dotted copies' members as children of one ``w.d``
# row on that copy's line, and Ivy reads ``pop`` written in ``inner`` as no member
# of ``inner``'s copy, whichever module is copied first: each dotted copy keeps the
# children its own module declares at its level.
SHARED_NAME_HEAD = CONT_TOP + _inner_module("pop") + POPPING_INNER2 + OBJECT_W
OUTER_ARR_THEN_BRR = _text(
    "module outer = {", "    " + COPY_TOP, "    " + COPY_BRR, "}", ""
)
OUTER_BRR_THEN_ARR = _text(
    "module outer = {", "    " + COPY_BRR, "    " + COPY_TOP, "}", ""
)
ARR_WRITING_W_D_TWICE = _text(
    "module arr(dom,rng) = {",
    "    instance w.d : inner(rng)",
    "    instance w.d : inner2(rng)",
    "}",
    "",
)
OUTER_AT_TWO_DEPTHS = _text(
    "module outer = {",
    "    " + COPY_TOP,
    "    object q = {",
    "        instance w.d : inner2(byte)",
    "    }",
    "}",
    "",
)
SHARED_LIVE = [("w.d.pop", "target"), ("w.d.push", "target")]
SHARED_WRONG = [("w.d.push", "pop"), ("w.d.push", "w.d.pop")]
# ``inner`` and ``inner2`` declaring a type, an individual or a relation beside
# their actions: lines the copy step reads no declared name from, so neither
# module's names are decided.
INNER_WITH_STATE = _text(
    "module inner(r) = {",
    "    type t",
    "    individual cur : t",
    "    relation seen(X:r)",
    "    action push(c:r) = {",
    "        call target(c);",
    "        call pop",
    "    }",
    "    action quiet(c:r)",
    "}",
    "",
)
INNER2_WITH_STATE = _text(
    "module inner2(r) = {",
    "    individual cur2 : r",
    "    action pop(c:r) = {",
    "        call target(c)",
    "    }",
    "}",
    "",
)
STATE_HEAD = CONT_TOP + INNER_WITH_STATE + INNER2_WITH_STATE + OBJECT_W
SHARED_NAME_HEAD_WITHOUT_W = CONT_TOP + _inner_module("pop") + POPPING_INNER2
OUTER_COPYING_ARR_TWICE = _text(
    "module outer = {", "    " + COPY_TOP, "    instance t2 : arr(pos,byte)", "}", ""
)
ONE_LINE_ARR_AND_BRR = _text(COPY_TOP + " " + COPY_BRR)
# Other writers of ``w.d`` beside a dotted copy, in the copied module's body or an
# outer module's: a plain ``object w = { object d = {...} }``, or a module copied
# into ``w.d`` by a ``w.d`` written undotted (``instance d`` in ``w``).
ARR_DECLARING_W_D_PLAINLY = _text(
    "module arr(dom,rng) = {",
    "    object w = {",
    "        object d = {",
    "            action pop(c:rng) = {",
    "                call target(c)",
    "            }",
    "        }",
    "    }",
    "    instance w.d : inner(rng)",
    "}",
    "",
)
OUTER_DECLARING_W_D_PLAINLY = _text(
    "module outer = {",
    "    object w = {",
    "        object d = {",
    "            action pop(c:byte) = {",
    "                call target(c)",
    "            }",
    "        }",
    "    }",
    "    " + COPY_TOP,
    "}",
    "",
)
ARR_COPYING_INNER2_AS_W_D = _text(
    "module arr(dom,rng) = {",
    "    object w = {",
    "        instance d : inner2(rng)",
    "    }",
    "    instance w.d : inner(rng)",
    "}",
    "",
)
OUTER_COPYING_INNER2_AS_D = _text(
    "module outer = {", "    instance d : inner2(byte)", "    " + COPY_TOP, "}", ""
)
# ``inner`` holding a dotted copy ``s.e`` in a plain object, and ``inner2`` declaring
# an ``s`` of its own, beside ``inner3``, whose ``push3`` calls ``target``.
PUSHING_INNER3 = _text(
    "module inner3(r) = {",
    "    action push3(c:r) = {",
    "        call target(c)",
    "    }",
    "}",
    "",
)
INNER_COPYING_S_E_IN_S2 = _text(
    "module inner(r) = {",
    "    action push(c:r) = {",
    "        call target(c)",
    "    }",
    "    object s2 = {",
    "        instance s.e : inner3(r)",
    "    }",
    "}",
    "",
)
INNER2_DECLARING_S = _text(
    "module inner2(r) = {",
    "    object s = {",
    "        action idle6 = {}",
    "    }",
    "    action pop(c:r) = {",
    "        call target(c)",
    "    }",
    "}",
    "",
)
# ``inner3`` calling ``pop4`` too, and ``inner4``, whose ``pop4`` calls ``target``,
# copied into ``s.e`` by ``outer`` beside the nested copy's ``s.e``.
INNER3_CALLING_POP4 = _text(
    "module inner3(r) = {",
    "    action push3(c:r) = {",
    "        call target(c);",
    "        call pop4",
    "    }",
    "}",
    "",
)
POPPING_INNER4 = _text(
    "module inner4(r) = {",
    "    action pop4(c:r) = {",
    "        call target(c)",
    "    }",
    "}",
    "",
)
OUTER_COPYING_INNER4_AS_S_E = _text(
    "module outer = {",
    "    " + COPY_TOP,
    "    " + COPY_BRR,
    "    instance s.e : inner4(byte)",
    "}",
    "",
)

SHARED_NAME_SHAPES = [
    # Two modules under one name in one outermost copy: copied by two lines of a
    # module's body, in either order, by ``instantiate`` or by ``instance``; written
    # twice in one module's body; and written at two depths of one module's body.
    pytest.param(
        SHARED_NAME_HEAD
        + ARR_WRITING_W_D
        + BRR_WRITING_W_D_OF_INNER2
        + OUTER_ARR_THEN_BRR
        + _text("instantiate outer"),
        SHARED_LIVE,
        SHARED_WRONG,
        1,
        id="two_modules_share_one_name_in_one_copy",
    ),
    pytest.param(
        SHARED_NAME_HEAD
        + ARR_WRITING_W_D
        + BRR_WRITING_W_D_OF_INNER2
        + OUTER_BRR_THEN_ARR
        + _text("instantiate outer"),
        SHARED_LIVE,
        SHARED_WRONG,
        1,
        id="two_modules_share_one_name_copied_in_the_other_order",
    ),
    pytest.param(
        SHARED_NAME_HEAD
        + ARR_WRITING_W_D
        + BRR_WRITING_W_D_OF_INNER2
        + OUTER_ARR_THEN_BRR
        + _text("instance o : outer"),
        SHARED_LIVE,
        SHARED_WRONG,
        1,
        id="two_modules_share_one_name_in_an_instance",
    ),
    pytest.param(
        SHARED_NAME_HEAD + ARR_WRITING_W_D_TWICE + _text(COPY_TOP),
        SHARED_LIVE,
        SHARED_WRONG,
        1,
        id="one_module_body_writes_one_name_twice",
    ),
    pytest.param(
        SHARED_NAME_HEAD
        + ARR_WRITING_W_D
        + OUTER_AT_TWO_DEPTHS
        + _text("instantiate outer"),
        SHARED_LIVE,
        SHARED_WRONG,
        1,
        id="two_modules_share_one_name_at_two_depths",
    ),
    # A plain declaration of ``w.d``, or another module copied undotted into it, read
    # in the same outermost copy writes ``w.d``'s members on that copy's line too:
    # ``inner``'s copy keeps the ``push`` its module declares, never ``pop``.
    pytest.param(
        SHARED_NAME_HEAD_WITHOUT_W + ARR_DECLARING_W_D_PLAINLY + _text(COPY_TDATA),
        [("tdata.w.d.pop", "target"), ("tdata.w.d.push", "target")],
        [("tdata.w.d.push", "tdata.w.d.pop")],
        1,
        id="the_module_declares_w_d_plainly_beside_the_copy",
    ),
    pytest.param(
        SHARED_NAME_HEAD_WITHOUT_W + ARR_DECLARING_W_D_PLAINLY + _text(COPY_TOP),
        SHARED_LIVE,
        [("w.d.push", "w.d.pop")],
        1,
        id="the_module_declares_w_d_plainly_beside_the_copy_instantiated",
    ),
    pytest.param(
        SHARED_NAME_HEAD_WITHOUT_W
        + ARR_WRITING_W_D
        + OUTER_DECLARING_W_D_PLAINLY
        + _text("instantiate outer"),
        SHARED_LIVE,
        [("w.d.push", "w.d.pop")],
        1,
        id="an_outer_module_declares_w_d_plainly_beside_the_copy",
    ),
    pytest.param(
        SHARED_NAME_HEAD_WITHOUT_W
        + ARR_WRITING_W_D
        + OUTER_DECLARING_W_D_PLAINLY
        + _text("instance o : outer"),
        [("o.w.d.pop", "target"), ("o.w.d.push", "target")],
        [("o.w.d.push", "o.w.d.pop")],
        1,
        id="an_outer_module_declares_w_d_plainly_beside_the_copy_in_an_instance",
    ),
    pytest.param(
        SHARED_NAME_HEAD_WITHOUT_W + ARR_COPYING_INNER2_AS_W_D + _text(COPY_TDATA),
        [("tdata.w.d.pop", "target"), ("tdata.w.d.push", "target")],
        [("tdata.w.d.push", "tdata.w.d.pop")],
        1,
        id="the_module_copies_another_module_as_w_d",
    ),
    pytest.param(
        SHARED_NAME_HEAD_WITHOUT_W + ARR_COPYING_INNER2_AS_W_D + _text(COPY_TOP),
        SHARED_LIVE,
        [("w.d.push", "w.d.pop")],
        1,
        id="the_module_copies_another_module_as_w_d_instantiated",
    ),
    pytest.param(
        SHARED_NAME_HEAD_WITHOUT_W
        + ARR_WRITING_W_D
        + OUTER_COPYING_INNER2_AS_D
        + _text("instance w : outer"),
        SHARED_LIVE,
        [("w.d.push", "w.d.pop")],
        1,
        id="an_outer_copy_named_w_copies_another_module_as_d",
    ),
]

# A scope nested in a dotted copy's module: ``inner`` and ``inner2`` each declaring an
# object ``o``, ``inner``'s ``push`` in it calling ``target`` and then ``pop``,
# ``inner2``'s ``pop`` in it calling ``target``; the same ``o`` as copies of
# ``inner3`` and ``inner4`` by an undotted ``instance o``; and ``inner`` declaring
# ``o`` alone, with or without an ``individual`` line in it, which leaves the names
# its body declares undecided. Tier 1 gives each copy's ``o`` members as children of
# one ``w.d.o`` row, on the line of the first copy writing ``w.d``.
INNER_HOLDING_O = _text(
    "module inner(r) = {",
    "    object o = {",
    "        action push(c:r) = {",
    "            call target(c);",
    "            call pop",
    "        }",
    "    }",
    "}",
    "",
)
INNER2_HOLDING_O = _text(
    "module inner2(r) = {",
    "    object o = {",
    "        action pop(c:r) = {",
    "            call target(c)",
    "        }",
    "    }",
    "}",
    "",
)
INNER3_PUSHING = _text(
    "module inner3(r) = {",
    "    action push(c:r) = {",
    "        call target(c);",
    "        call pop",
    "    }",
    "}",
    "",
)
INNER4_POPPING = _text(
    "module inner4(r) = {",
    "    action pop(c:r) = {",
    "        call target(c)",
    "    }",
    "}",
    "",
)
INNER_COPYING_O = _text("module inner(r) = {", "    instance o : inner3(r)", "}", "")
INNER2_COPYING_O = _text("module inner2(r) = {", "    instance o : inner4(r)", "}", "")
INNER_HOLDING_O_ALONE = _text(
    "module inner(r) = {",
    "    object o = {",
    "        action push(c:r) = {",
    "            call target(c)",
    "        }",
    "    }",
    "}",
    "",
)
INNER_HOLDING_O_UNDECIDED = _text(
    "module inner(r) = {",
    "    object o = {",
    "        individual cur : r",
    "        action push(c:r) = {",
    "            call target(c)",
    "        }",
    "    }",
    "}",
    "",
)
ARR_AND_BRR_IN_OUTER = (
    ARR_WRITING_W_D
    + BRR_WRITING_W_D_OF_INNER2
    + OUTER_ARR_THEN_BRR
    + _text("instantiate outer")
)
NESTED_O_LIVE = [("w.d.o.pop", "target"), ("w.d.o.push", "target")]
NESTED_O_WRONG = [("w.d.o.push", "w.d.o.pop")]

# A scope nested in a dotted copy keeps the children its own body declares, or its
# module's for a nested copy: two modules declaring one nested ``o`` in one outermost
# copy, as objects or as copies, and one module declaring ``o`` alone.
NESTED_SCOPES_IN_A_DOTTED_COPY = [
    pytest.param(
        CONT_TOP + INNER_HOLDING_O + INNER2_HOLDING_O + OBJECT_W + ARR_AND_BRR_IN_OUTER,
        NESTED_O_LIVE,
        NESTED_O_WRONG,
        1,
        id="two_modules_declare_one_nested_object",
    ),
    pytest.param(
        CONT_TOP
        + INNER3_PUSHING
        + INNER4_POPPING
        + INNER_COPYING_O
        + INNER2_COPYING_O
        + OBJECT_W
        + ARR_AND_BRR_IN_OUTER,
        NESTED_O_LIVE,
        NESTED_O_WRONG,
        1,
        id="two_modules_copy_one_nested_instance",
    ),
    pytest.param(
        CONT_TOP + INNER_HOLDING_O_ALONE + OBJECT_W + ARR_WRITING_W_D + _text(COPY_TOP),
        [("w.d.o.push", "target")],
        [],
        1,
        id="one_module_with_a_nested_object",
    ),
]

# A name the copied module declares whose row Tier 1 places on another line: an
# object member merged under an existing row of its qualified name (a plain ``w.d.o``
# declared before the copy, or the first copy's ``w.d.o``) has no child on the copy's
# line, and an object ``o`` declared at top level is a decoy a name resolving outward
# would reach. ``inner`` declares ``o`` and ``go``, which calls ``o.push``; or ``o``
# and a monitor ``after o.push``.
DECOY_O_PUSH = _text("object o = {", "    action push(c:byte) = {}", "}", "")
DECOY_O_POP = _text("object o = {", "    action pop(c:byte) = {}", "}", "")
INNER_HOLDING_O_AND_GO = _text(
    "module inner(r) = {",
    "    object o = {",
    "        action push(c:r) = {",
    "            call target(c)",
    "        }",
    "    }",
    "    action go(c:r) = {",
    "        call o.push(c)",
    "    }",
    "}",
    "",
)
INNER_MONITORING_O_PUSH = _text(
    "module inner(r) = {",
    "    object o = {",
    "        action push(c:r) = {",
    "            call target(c)",
    "        }",
    "    }",
    "    action go(c:r) = {}",
    "    after o.push {",
    "        call target(0)",
    "    }",
    "}",
    "",
)
INNER2_MONITORING_O_POP = _text(
    "module inner2(r) = {",
    "    object o = {",
    "        action pop(c:r) = {",
    "            call target(c)",
    "        }",
    "    }",
    "    after o.pop {",
    "        call target(0)",
    "    }",
    "    object y = { ...",
    "        action yy(c:r) = {}",
    "    }",
    "}",
    "",
)
PLAIN_W_HOLDING_D_O = _text(
    "object w = {",
    "    action idle = {}",
    "    object d = {",
    "        object o = {",
    "            action other = {}",
    "        }",
    "    }",
    "}",
    "",
)
SAME_MODULE_ON_TWO_LINES_BESIDE_A_DECOY = (
    CONT_TOP
    + DECOY_O_PUSH
    + INNER_HOLDING_O_AND_GO
    + OBJECT_W
    + ARR_WRITING_W_D
    + _text(COPY_TOP, COPY_T2)
)

# A monitor of a declared object's action whose row is on another line: credited to
# the copy's ``o``, never the decoy. One copy beside a plain ``w.d.o``; and the second
# of two copies on two lines, read with no rows of its own (its ``o`` merged under
# the first copy's ``w.d.o``), beside a continuation ``y``.
MONITORED_OBJECT_SHAPES = [
    pytest.param(
        CONT_TOP
        + DECOY_O_PUSH
        + INNER_MONITORING_O_PUSH
        + PLAIN_W_HOLDING_D_O
        + ARR_WRITING_W_D
        + _text(COPY_TOP),
        [("w.d.o.push", "target")],
        [("o.push", "target")],
        1,
        id="a_monitor_of_a_declared_object_merged_under_a_plain_one",
    ),
    pytest.param(
        CONT_TOP
        + DECOY_O_POP
        + INNER_HOLDING_O_ALONE
        + INNER2_MONITORING_O_POP
        + OBJECT_W
        + ARR_WRITING_W_D
        + BRR_WRITING_W_D_OF_INNER2
        + _text(COPY_TOP, COPY_BRR),
        NESTED_O_LIVE,
        [("o.pop", "target")],
        1,
        id="a_second_copy_with_no_rows_monitors_its_declared_object",
    ),
]

# A ``...`` continuation of ``y`` in ``inner`` beside ``inner2``'s plain ``object y``,
# in one outermost copy, at the copied module's level or in a nested ``o``: ``inner``
# declares no ``y`` plainly, so Ivy names the continuation's ``push`` ``y.push``, and
# ``inner2``'s ``y`` is not ``inner``'s copy's member.
INNER2_PLAIN_Y = _text(
    "module inner2(r) = {",
    "    object y = {",
    "        action pop(c:r) = {",
    "            call target(c)",
    "        }",
    "    }",
    "}",
    "",
)
INNER2_PLAIN_Y_PUSH = _text(
    "module inner2(r) = {",
    "    object y = {",
    "        action push(c:r) = {}",
    "    }",
    "}",
    "",
)
INNER_O_CONTINUING_Y = _text(
    "module inner(r) = {",
    "    object o = {",
    "        action go(c:r) = {}",
    "        object y = { ...",
    "            action push(c:r) = {",
    "                call target(c)",
    "            }",
    "        }",
    "    }",
    "}",
    "",
)
INNER2_O_PLAIN_Y_PUSH = _text(
    "module inner2(r) = {",
    "    object o = {",
    "        object y = {",
    "            action push(c:r) = {}",
    "        }",
    "    }",
    "}",
    "",
)
CONTINUATIONS_BESIDE_A_PLAIN_OBJECT = [
    pytest.param(
        CONT_TOP
        + INNER_CONTINUING_Y
        + INNER2_PLAIN_Y
        + OBJECT_W
        + ARR_AND_BRR_IN_OUTER,
        [("w.d.y.pop", "target"), ("y.push", "target")],
        [("w.d.y.push", "target")],
        1,
        id="a_continued_object_beside_another_modules_plain_one",
    ),
    pytest.param(
        CONT_TOP
        + INNER_CONTINUING_Y
        + INNER2_PLAIN_Y_PUSH
        + OBJECT_W
        + ARR_AND_BRR_IN_OUTER,
        [("y.push", "target")],
        [("w.d.y.push", "target")],
        1,
        id="a_continued_object_beside_another_modules_plain_one_of_its_action",
    ),
    pytest.param(
        CONT_TOP
        + INNER_O_CONTINUING_Y
        + INNER2_O_PLAIN_Y_PUSH
        + OBJECT_W
        + ARR_AND_BRR_IN_OUTER,
        [("y.push", "target")],
        [("w.d.o.y.push", "target")],
        1,
        id="a_nested_continued_object_beside_another_modules_plain_one",
    ),
]

# Two modules copied under one name, each declaring an action ``push`` with formals of
# another sort: ``inner``'s ``push(c:r)`` calls ``c.get`` with ``r`` the object
# ``cell``, ``inner2``'s takes ``cell2``. Their rows agree in name, not in formals.
CELLS = _text(
    "object cell = {",
    "    type this",
    "    action get(x:this) = {",
    "        call target(0)",
    "    }",
    "}",
    "",
    "object cell2 = {",
    "    type this",
    "    action get(x:this) = {}",
    "}",
    "",
)
INNER_GETTING = _text(
    "module inner(r) = {",
    "    action push(c:r) = {",
    "        call c.get",
    "    }",
    "}",
    "",
)
INNER2_PUSHING_NOTHING = _text(
    "module inner2(r) = {", "    action push(c:r) = {}", "}", ""
)
INNER_GETTING_IN_O = _text(
    "module inner(r) = {",
    "    object o = {",
    "        action push(c:r) = {",
    "            call c.get",
    "        }",
    "    }",
    "}",
    "",
    "module inner2(r) = {",
    "    object o = {",
    "        action push(c:r) = {}",
    "    }",
    "}",
    "",
)
ARR_AND_BRR = ARR_WRITING_W_D + BRR_WRITING_W_D_OF_INNER2
BRR_THEN_ARR_IN_OUTER = _text(
    "module outer = {",
    "    instantiate brr(pos,cell2)",
    "    instantiate arr(pos,cell)",
    "}",
    "",
    "instantiate outer",
)
ARR_COPYING_INNER2_THEN_INNER = _text(
    "module arr(dom,rng,rng2) = {",
    "    instance w.d : inner2(rng2)",
    "    instance w.d : inner(rng)",
    "}",
    "",
    "instantiate arr(pos,cell,cell2)",
)
GET_LIVE = [("cell.get", "target"), ("w.d.push", "cell.get")]
# ``inner`` calling ``c.get`` in a monitor of its bodiless or empty ``push``, ``after``
# or ``implement``, and ``arr`` copied first: the monitor takes its formals from the
# rows of ``push``, which disagree.
INNER_MONITORING_PUSH = _text(
    "module inner(r) = {",
    "    action push(c:r) = {}",
    "    after push {",
    "        call c.get",
    "    }",
    "}",
    "",
)
INNER_IMPLEMENTING_PUSH = _text(
    "module inner(r) = {",
    "    action push(c:r)",
    "    implement push {",
    "        call c.get",
    "    }",
    "}",
    "",
)
ARR_THEN_BRR_IN_OUTER = _text(
    "module outer = {",
    "    instantiate arr(pos,cell)",
    "    instantiate brr(pos,cell2)",
    "}",
    "",
    "instantiate outer",
)
ARR_COPYING_INNER_THEN_INNER2 = _text(
    "module arr(dom,rng,rng2) = {",
    "    instance w.d : inner(rng)",
    "    instance w.d : inner2(rng2)",
    "}",
    "",
    "instantiate arr(pos,cell,cell2)",
)

# Dotted copies the stored build reads in part or not at all: a missing edge, never a
# wrong one. A dotted copy whose module holds a line the copy step reads no declared
# name from (a ``type``, an ``individual`` or a ``relation`` line) gives no copy, as
# which children on its line are its own is undecided: one whose module instantiates
# a helper, one alone under its name, one copied twice under it, and two modules
# under one name; so does such a scope nested in a dotted copy. Two copy statements
# on one line: the copy step makes a copy of the line's first statement only, so
# ``arr`` is read by its module's names and ``brr`` gives nothing. Each: the file,
# Ivy's edges, the edges the stored build leaves out, and the edges a reading of
# every child would give.
DOTTED_COPIES_WITH_MISSING_EDGES = [
    pytest.param(
        CONT_TOP
        + PUSHING_HELPER
        + INNER_WITH_A_TYPE_INSTANTIATING_HELPER
        + OBJECT_W
        + ARR_WRITING_W_D
        + _text(COPY_TOP),
        [("w.d.hpush", "target"), ("w.d.push", "target")],
        [("w.d.hpush", "target"), ("w.d.push", "target")],
        [],
        id="the_copied_module_with_undecided_names_instantiates_a_helper",
    ),
    pytest.param(
        STATE_HEAD + ARR_WRITING_W_D + _text(COPY_TOP),
        [("w.d.push", "target")],
        [("w.d.push", "target")],
        [("w.d.push", "w.d.pop")],
        id="a_module_with_undecided_names_alone_under_its_name",
    ),
    pytest.param(
        STATE_HEAD
        + ARR_WRITING_W_D
        + OUTER_COPYING_ARR_TWICE
        + _text("instantiate outer"),
        [("w.d.push", "target")],
        [("w.d.push", "target")],
        [("w.d.push", "w.d.pop")],
        id="one_module_with_undecided_names_copied_twice_under_one_name",
    ),
    pytest.param(
        STATE_HEAD
        + ARR_WRITING_W_D
        + BRR_WRITING_W_D_OF_INNER2
        + OUTER_ARR_THEN_BRR
        + _text("instantiate outer"),
        SHARED_LIVE,
        SHARED_LIVE,
        [("w.d.push", "w.d.pop")],
        id="two_modules_with_undecided_names_share_one_name",
    ),
    pytest.param(
        SHARED_NAME_HEAD
        + ARR_WRITING_W_D
        + BRR_WRITING_W_D_OF_INNER2
        + ONE_LINE_ARR_AND_BRR,
        SHARED_LIVE,
        [("w.d.pop", "target")],
        [("w.d.push", "w.d.pop")],
        id="two_copy_statements_on_one_line",
    ),
    pytest.param(
        STATE_HEAD + ARR_WRITING_W_D + BRR_WRITING_W_D_OF_INNER2 + ONE_LINE_ARR_AND_BRR,
        SHARED_LIVE,
        SHARED_LIVE,
        [("w.d.push", "w.d.pop")],
        id="two_copy_statements_on_one_line_with_undecided_names",
    ),
    # With no object ``w``, the copies of ``inner`` and ``inner2`` in ``outer``'s copy
    # hold Tier 1's row named ``w.d`` as written and read every child of it, so the
    # dotted copy ``s.e`` written in ``inner``'s ``s2`` resolves ``s`` through
    # ``inner2``'s ``s``, which Ivy does not read there: no row holds the name it
    # resolves to, and that copy gives nothing, ``push3``'s edge missing.
    pytest.param(
        CONT_TOP
        + PUSHING_INNER3
        + INNER_COPYING_S_E_IN_S2
        + INNER2_DECLARING_S
        + ARR_WRITING_W_D
        + BRR_WRITING_W_D_OF_INNER2
        + OUTER_ARR_THEN_BRR
        + _text("instantiate outer"),
        [("s.e.push3", "target"), ("w.d.pop", "target"), ("w.d.push", "target")],
        [("s.e.push3", "target")],
        [("w.d.push", "w.d.pop")],
        id="a_nested_dotted_copy_beside_another_modules_object",
    ),
    # The same, with ``outer`` copying ``inner4`` into ``s.e``: the nested ``s.e``
    # copy gives nothing, so ``push3``'s edges are missing and no copy reads
    # ``pop4`` as ``push3``'s fellow member.
    pytest.param(
        CONT_TOP
        + INNER3_CALLING_POP4
        + POPPING_INNER4
        + INNER_COPYING_S_E_IN_S2
        + INNER2_DECLARING_S
        + ARR_WRITING_W_D
        + BRR_WRITING_W_D_OF_INNER2
        + OUTER_COPYING_INNER4_AS_S_E
        + _text("instantiate outer"),
        [
            ("s.e.pop4", "target"),
            ("s.e.push3", "target"),
            ("w.d.pop", "target"),
            ("w.d.push", "target"),
        ],
        [("s.e.push3", "target")],
        [("s.e.push3", "s.e.pop4"), ("w.d.push", "w.d.pop")],
        id="a_nested_dotted_copy_beside_another_modules_object_and_another_writer",
    ),
    # Two modules declaring one nested ``o``, copied on two lines: Tier 1 gives both
    # copies' ``o`` members as children of one ``w.d.o`` row on the first copy's line,
    # so the second copy's line holds no ``o`` of its own and its ``pop`` is missing;
    # the first copy's ``o`` keeps its own ``push``. A nested ``o`` whose names are
    # undecided is not read: its ``push`` is missing.
    pytest.param(
        CONT_TOP
        + INNER_HOLDING_O
        + INNER2_HOLDING_O
        + OBJECT_W
        + ARR_WRITING_W_D
        + BRR_WRITING_W_D_OF_INNER2
        + _text(COPY_TOP, COPY_BRR),
        NESTED_O_LIVE,
        [("w.d.o.pop", "target")],
        NESTED_O_WRONG,
        id="two_modules_declare_one_nested_object_on_two_lines",
    ),
    pytest.param(
        CONT_TOP
        + INNER_HOLDING_O_UNDECIDED
        + OBJECT_W
        + ARR_WRITING_W_D
        + _text(COPY_TOP),
        [("w.d.o.push", "target")],
        [("w.d.o.push", "target")],
        [],
        id="a_nested_object_with_undecided_names",
    ),
    # A declared object merged under a plain ``w.d.o`` declared before the copy: the
    # copy's line holds ``go`` but no ``o``, so ``o``'s ``push`` is not read; ``o`` is
    # still the copy's member, so ``go``'s ``o.push`` is the copy's, never the decoy.
    pytest.param(
        CONT_TOP
        + DECOY_O_PUSH
        + INNER_HOLDING_O_AND_GO
        + PLAIN_W_HOLDING_D_O
        + ARR_WRITING_W_D
        + _text(COPY_TOP),
        [("w.d.go", "w.d.o.push"), ("w.d.o.push", "target")],
        [("w.d.o.push", "target")],
        [("w.d.go", "o.push")],
        id="a_declared_object_merged_under_a_plain_one",
    ),
    # Two modules under one name each declaring ``push`` with formals of another
    # sort, in one outermost copy (``brr`` copied first), in one module body, and
    # nested in ``o``: the rows of ``push`` disagree in their formals, so neither
    # ``push`` body is read, never through the other's formals.
    pytest.param(
        CONT_TOP
        + CELLS
        + INNER_GETTING
        + INNER2_PUSHING_NOTHING
        + OBJECT_W
        + ARR_AND_BRR
        + BRR_THEN_ARR_IN_OUTER,
        GET_LIVE,
        [("w.d.push", "cell.get")],
        [("w.d.push", "cell2.get")],
        id="two_modules_declare_one_action_with_other_formals",
    ),
    pytest.param(
        CONT_TOP
        + CELLS
        + INNER_GETTING
        + INNER2_PUSHING_NOTHING
        + OBJECT_W
        + ARR_COPYING_INNER2_THEN_INNER,
        GET_LIVE,
        [("w.d.push", "cell.get")],
        [("w.d.push", "cell2.get")],
        id="one_module_body_copies_two_modules_declaring_one_action",
    ),
    pytest.param(
        CONT_TOP
        + CELLS
        + INNER_GETTING_IN_O
        + OBJECT_W
        + ARR_AND_BRR
        + BRR_THEN_ARR_IN_OUTER,
        [("cell.get", "target"), ("w.d.o.push", "cell.get")],
        [("w.d.o.push", "cell.get")],
        [("w.d.o.push", "cell2.get")],
        id="two_modules_declare_one_nested_action_with_other_formals",
    ),
    pytest.param(
        CONT_TOP
        + CELLS
        + INNER_MONITORING_PUSH
        + INNER2_PUSHING_NOTHING
        + OBJECT_W
        + ARR_AND_BRR
        + ARR_THEN_BRR_IN_OUTER,
        GET_LIVE,
        [("w.d.push", "cell.get")],
        [("w.d.push", "cell2.get")],
        id="a_monitor_of_one_action_with_other_formals",
    ),
    pytest.param(
        CONT_TOP
        + CELLS
        + INNER_IMPLEMENTING_PUSH
        + INNER2_PUSHING_NOTHING
        + OBJECT_W
        + ARR_COPYING_INNER_THEN_INNER2,
        GET_LIVE,
        [("w.d.push", "cell.get")],
        [("w.d.push", "cell2.get")],
        id="an_implement_of_one_action_with_other_formals",
    ),
    # A dotted copy written in an object of the copied module: that object's level
    # declares a dotted name, so its names are undecided and it is not read.
    pytest.param(
        CONT_TOP
        + PUSHING_INNER3
        + INNER_COPYING_S_E_IN_S2
        + OBJECT_W
        + ARR_WRITING_W_D
        + _text(COPY_TOP),
        [("s.e.push3", "target"), ("w.d.push", "target")],
        [("s.e.push3", "target")],
        [],
        id="a_dotted_copy_in_an_object_of_the_copied_module",
    ),
]

# Dotted names the copy step reads without looking under an object, beside the
# shapes above: an ``instantiate``'s copy that holds Tier 1's top-level row named
# ``w.d`` itself (no ``w`` is declared anywhere), read as a nested copy whose row it
# holds; a dotted ``instance`` outside any module's body, at top level or in an
# object, an outermost copy; and a copy, in a continuation, of a module with no
# dotted copy, whose rows Tier 1 names with the continuation's name.
DOTTED_COPY_CONTROLS = [
    pytest.param(
        DOTTED_HEAD + ARR_WRITING_W_D + _text(COPY_TOP),
        [("w.d.push", "target")],
        [],
        1,
        id="no_object_w_and_a_bare_instantiate",
    ),
    pytest.param(
        DOTTED_HEAD + OBJECT_W + _text("instance w.d : inner(byte)"),
        [("w.d.push", "target")],
        [],
        1,
        id="a_dotted_instance_at_top_level",
    ),
    pytest.param(
        DOTTED_HEAD
        + OBJECT_W
        + _text("object z = {", "    instance w.d : inner(byte)", "}"),
        [("w.d.push", "target")],
        [],
        1,
        id="a_dotted_instance_in_an_object",
    ),
    pytest.param(
        CONT_TOP + PLAIN_ARR + _text("object frame = { ...", "    " + COPY_TDATA, "}"),
        [("frame.tdata.push", "target")],
        [],
        1,
        id="an_instance_in_a_continuation",
    ),
    pytest.param(
        CONT_TOP + PLAIN_ARR + _text("object frame = { ...", "    " + COPY_TOP, "}"),
        [("frame.push", "target")],
        [],
        1,
        id="an_instantiate_in_a_continuation",
    ),
]

# A file with dotted copies of two modules under one name, and one with a single
# dotted copy.
DOTTED_COPIES_READ_TWICE = [
    pytest.param(
        SHARED_NAME_HEAD
        + ARR_WRITING_W_D
        + BRR_WRITING_W_D_OF_INNER2
        + OUTER_ARR_THEN_BRR
        + _text("instantiate outer"),
        id="two_modules_under_one_name",
    ),
    pytest.param(
        DOTTED_HEAD + OBJECT_W + ARR_WRITING_W_D + _text(COPY_TOP),
        id="one_module_under_one_name",
    ),
]

# A dotted copy across files: ``lib.ivy`` declares ``target`` and ``inner``, ``arr``
# sits in ``lib.ivy`` or in ``m.ivy``, and ``m.ivy`` includes ``lib``, declares ``w``
# and copies ``arr``. ``m.ivy``'s File scope holds ``lib.ivy``, so the copy's call
# reaches ``target`` there; with each file its own scope, no edge crosses files.
ACROSS_SCOPES = {"m.ivy": {"m.ivy", "lib.ivy"}, "lib.ivy": {"lib.ivy"}}
LIB_WITH_INNER = (
    "#lang ivy1.7\n\ntype pos\ntype byte\n\naction target(c:byte) = {}\n\n"
    "module inner(r) = {\n    action push(c:r) = {\n        call target(c)\n    }\n}\n"
)
ARR_IN_TEXT = "module arr(dom,rng) = {\n    instance w.d : inner(rng)\n}\n"
OBJECT_W_IN_M = "object w = {\n    action idle = {}\n}\n\n"
INCLUDING_LIB = "#lang ivy1.7\n\ninclude lib\n\n"
DOTTED_ACROSS_FILES = [
    pytest.param(
        {
            "lib.ivy": LIB_WITH_INNER + "\n" + ARR_IN_TEXT,
            "m.ivy": INCLUDING_LIB + OBJECT_W_IN_M + "instantiate arr(pos,byte)\n",
        },
        id="both_modules_in_the_included_file",
    ),
    pytest.param(
        {
            "lib.ivy": LIB_WITH_INNER,
            "m.ivy": INCLUDING_LIB
            + OBJECT_W_IN_M
            + ARR_IN_TEXT
            + "\ninstantiate arr(pos,byte)\n",
        },
        id="the_dotted_copys_module_in_the_included_file",
    ),
    pytest.param(
        {
            "lib.ivy": LIB_WITH_INNER + "\n" + ARR_IN_TEXT,
            "m.ivy": INCLUDING_LIB + OBJECT_W_IN_M + "instance tdata : arr(pos,byte)\n",
        },
        id="both_modules_in_the_included_file_in_an_instance",
    ),
]


class TestADottedCopyInAModulesBody:
    """A dotted copy in a module's body gives each copy Ivy's ``CALLS`` edges or none.

    Ivy expands ``instance w.d : inner(rng)`` written in a module's body, in each
    copy of the module, under the object ``w.d`` names there: a module parameter's
    argument first, else the innermost scope around it whose members hold ``w``
    (the copy's own ``w``, an enclosing object's), else ``w`` as written. A copy
    whose own rows hold a row of the name as written (Tier 1's top-level row named
    ``w.d``, with no object ``w`` anywhere) reads the dotted copy from that row, as
    it reads any nested copy whose row it holds. Otherwise Tier 1 gives the dotted
    copy's members as children of a row of the qualified name, beside that object's
    own members and those of any other copy written under the name: its actions on
    the copy's line, an object or a copy merged under an existing row of its name,
    which may sit on another line. The stored build reads the dotted copy's bodies
    from the children on its line whose names its module declares at its own
    level, and each scope nested in it from the children its own body declares (a
    nested copy's, its module's); its members, through which a name written in it
    resolves before the copy that writes it, are those declared names, wherever
    their rows sit, never the object's other members. Each copy writing the name
    keeps its own calling node on its own line. A module or a nested scope whose
    declared names are undecided is not read, nor is an action whose rows there
    disagree in their formals (two modules declaring one name): a missing edge,
    never a wrong one.
    """

    @pytest.mark.parametrize(
        "source,live,wrong,copies",
        DOTTED_IN_A_MODULES_BODY
        + SHARED_NAME_SHAPES
        + NESTED_SCOPES_IN_A_DOTTED_COPY
        + MONITORED_OBJECT_SHAPES
        + CONTINUATIONS_BESIDE_A_PLAIN_OBJECT
        + DOTTED_COPY_CONTROLS,
    )
    def test_both_builds_give_ivys_edges_from_each_copys_line(
        self, tmp_path, source, live, wrong, copies
    ):
        root = write_texts(tmp_path, {"m.ivy": source})
        live_model = build_live(root, {})
        stored_model = build_stored(root, {})
        live_edges = _named_edges(calls_of(live_model))
        stored_edges = _named_edges(calls_of(stored_model))
        # Ivy's edges first: a change in Ivy's reading of a fixture shows here.
        assert live_edges == set(live)
        assert not set(wrong) & (live_edges | stored_edges), stored_edges
        assert stored_edges == set(live)
        # Each calling node sits on the line of the copy that writes it, one node
        # per such line, in both builds.
        for source_name in sorted({name for name, _ in live}):
            assert _calling_lines(stored_model, source_name) == _calling_lines(
                live_model, source_name
            ), source_name
        (pushing,) = {name for name, _ in live if name.endswith(".push")}
        assert len(_calling_lines(live_model, pushing)) == copies

    @pytest.mark.parametrize(
        "source,live,missing,wrong", DOTTED_COPIES_WITH_MISSING_EDGES
    )
    def test_a_dotted_copy_read_in_part_gives_ivys_edges_or_none(
        self, tmp_path, source, live, missing, wrong
    ):
        root = write_texts(tmp_path, {"m.ivy": source})
        live_model = build_live(root, {})
        stored_model = build_stored(root, {})
        live_edges = _named_edges(calls_of(live_model))
        stored_edges = _named_edges(calls_of(stored_model))
        assert live_edges == set(live)
        assert not set(wrong) & (live_edges | stored_edges), stored_edges
        # The copies not read give the missing edges; the stored build gives no other.
        assert stored_edges == set(live) - set(missing)
        for source_name in sorted({name for name, _ in stored_edges}):
            assert _calling_lines(stored_model, source_name) == _calling_lines(
                live_model, source_name
            ), source_name

    def test_a_second_copys_merged_object_gives_ivys_edges_or_none(self, tmp_path):
        source = SAME_MODULE_ON_TWO_LINES_BESIDE_A_DECOY
        root = write_texts(tmp_path, {"m.ivy": source})
        live_model = build_live(root, {})
        stored_model = build_stored(root, {})
        live = {("w.d.go", "w.d.o.push"), ("w.d.o.push", "target")}
        assert _named_edges(calls_of(live_model)) == live
        # No edge Ivy lacks: ``go``'s ``o.push`` is each copy's own ``o``'s.
        assert _named_edges(calls_of(stored_model)) == live
        first = _line(COPY_TOP, source) + 1
        second = _line(COPY_T2, source) + 1
        for model in (live_model, stored_model):
            assert _calling_lines(model, "w.d.go") == [first, second]
        assert _calling_lines(live_model, "w.d.o.push") == [first, second]
        # The second copy's ``o`` sits under the first copy's row, on the first
        # copy's line: its ``push`` body is not read, a missing calling node.
        assert _calling_lines(stored_model, "w.d.o.push") == [first]

    @pytest.mark.parametrize("files", DOTTED_ACROSS_FILES)
    def test_a_dotted_copy_across_files_gives_ivys_edges(self, tmp_path, files):
        root = write_texts(tmp_path, files)
        live_model = build_live(root, ACROSS_SCOPES)
        stored_model = build_stored(root, ACROSS_SCOPES)
        live_edges = calls_of(live_model)
        # Ivy's edge with each end's file: the copy's node in ``m.ivy``, its callee
        # declared in ``lib.ivy``.
        assert live_edges == {(("w.d.push", "m.ivy"), ("target", "lib.ivy"))}
        assert calls_of(stored_model) == live_edges
        assert _calling_lines(stored_model, "w.d.push") == _calling_lines(
            live_model, "w.d.push"
        )

    @pytest.mark.parametrize("source", DOTTED_COPIES_READ_TWICE)
    def test_the_copy_step_gives_the_same_references_on_every_call(
        self, tmp_path, source
    ):
        files = {
            path: (text, result.symbols)
            for path, (text, result) in extracted_files(
                tmp_path, {"m.ivy": source}
            ).items()
        }
        first = extract_copy_references(files)
        second = extract_copy_references(files)
        # The dotted copy gives references: the equality is not of two empty lists.
        assert any(ref.source_name == "w.d.push" for ref in first), first
        # The same references in the same order on each call.
        assert first == second


# A plain ``object y = {`` (or ``isolate y = {``) written in a module's body. Each
# fixture is one file ``m.ivy``: the top part declaring ``target``, a module ``arr``
# holding the plain ``y``, and a copy of ``arr``. Ivy hands a plain body the
# dictionary of the names it declares itself, so a name another body gives the
# object (a ``...`` continuation, wherever it is written) is no member there, though
# Tier 1 files it under the copy's ``y`` row. In the first two lists below ``y``'s
# ``push`` uses such a name, ``later``, beside a decoy ``later`` in a scope around
# ``y``, which Ivy's edge reaches; with no decoy Ivy rejects the file.
LATER_DECOY = _text("action later = {}", "")
CALLS_LATER = (
    "        action push(c:rng) = {",
    "            call later;",
    "            call target(c)",
    "        }",
)
PLAIN_Y_CALLING_LATER = ("    object y = {", *CALLS_LATER, "    }")
Y_CONTINUED_WITH_LATER = ("    object y = { ...", "        action later = {}", "    }")
LATER_LIVE = [("a.y.push", "later"), ("a.y.push", "target")]
LATER_WRONG = [("a.y.push", "a.y.later")]
INNER_OF_UNDECIDED_NAMES = _text(
    "module inner(r) = {",
    "    type t",
    "    action ipush(c:r) = {",
    "        call target(c)",
    "    }",
    "}",
    "",
)


def _arr(*lines: str, top: str = LATER_DECOY, copy: Tuple[str, ...] = (COPY_A,)) -> str:
    """Return ``CONT_TOP``, *top*, a module ``arr`` of body *lines*, and *copy*."""
    return CONT_TOP + top + _text("module arr(dom,rng) = {", *lines, "}", "", *copy)


# Each fixture, Ivy's ``CALLS`` edges, and the edges a plain body read by every child
# of the copy's ``y`` row gives instead. A continuation of ``y`` stands at the plain
# body's own level: after it, before it, twice, in a section block or around one; the
# copy made four ways; the name as a monitor's mixee and as a local's sort; an isolate.
PLAIN_BODIES_BESIDE_A_CONTINUATION = [
    pytest.param(
        _arr(*PLAIN_Y_CALLING_LATER, *Y_CONTINUED_WITH_LATER),
        LATER_LIVE,
        LATER_WRONG,
        id="continued_after_it",
    ),
    pytest.param(
        _arr(*Y_CONTINUED_WITH_LATER, *PLAIN_Y_CALLING_LATER),
        LATER_LIVE,
        LATER_WRONG,
        id="continued_before_it",
    ),
    pytest.param(
        _arr(
            *PLAIN_Y_CALLING_LATER,
            "    object y = { ...",
            "        action idle = {}",
            "    }",
            *Y_CONTINUED_WITH_LATER,
        ),
        LATER_LIVE,
        LATER_WRONG,
        id="continued_twice_after_it",
    ),
    pytest.param(
        _arr(*PLAIN_Y_CALLING_LATER, *Y_CONTINUED_WITH_LATER, copy=(COPY_TOP,)),
        [("y.push", "later"), ("y.push", "target")],
        [("y.push", "y.later")],
        id="copied_by_an_instantiate",
    ),
    pytest.param(
        _arr(
            *PLAIN_Y_CALLING_LATER,
            *Y_CONTINUED_WITH_LATER,
            copy=("object frame = {", "    instance a : arr(pos,byte)", "}"),
        ),
        [("frame.a.y.push", "later"), ("frame.a.y.push", "target")],
        [("frame.a.y.push", "frame.a.y.later")],
        id="copied_in_an_object",
    ),
    pytest.param(
        _arr(
            *PLAIN_Y_CALLING_LATER,
            *Y_CONTINUED_WITH_LATER,
            copy=(
                "module outer = {",
                "    instance a : arr(pos,byte)",
                "}",
                "",
                "instance o : outer",
            ),
        ),
        [("o.a.y.push", "later"), ("o.a.y.push", "target")],
        [("o.a.y.push", "o.a.y.later")],
        id="copied_in_a_module",
    ),
    pytest.param(
        _arr(
            *_section("specification", *PLAIN_Y_CALLING_LATER),
            *Y_CONTINUED_WITH_LATER,
        ),
        LATER_LIVE,
        LATER_WRONG,
        id="the_plain_body_in_a_section",
    ),
    pytest.param(
        _arr(
            *PLAIN_Y_CALLING_LATER,
            *_section("specification", *Y_CONTINUED_WITH_LATER),
        ),
        LATER_LIVE,
        LATER_WRONG,
        id="the_continuation_in_a_section",
    ),
    pytest.param(
        _arr("    isolate y = {", *CALLS_LATER, "    }", *Y_CONTINUED_WITH_LATER),
        LATER_LIVE,
        LATER_WRONG,
        id="a_plain_isolate",
    ),
    # ``before later`` in the plain body mixes into the decoy, not ``y``'s ``later``.
    pytest.param(
        _arr(
            "    object y = {",
            "        action push(c:rng) = {",
            "            call target(c)",
            "        }",
            "        before later {",
            "            call ping",
            "        }",
            "    }",
            *Y_CONTINUED_WITH_LATER,
            top=LATER_DECOY + _text("action ping = {}", ""),
        ),
        [("a.y.push", "target"), ("later", "ping")],
        [("a.y.later", "ping")],
        id="the_name_is_a_monitors_mixee",
    ),
    # A local's sort ``s``: the top-level object's, not the one the continuation
    # declares in ``y``.
    pytest.param(
        _arr(
            "    object y = {",
            "        action push(c:rng) = {",
            "            var v : s;",
            "            call v.poke;",
            "            call target(c)",
            "        }",
            "    }",
            "    object y = { ...",
            "        object s = {",
            "            type this",
            "            action poke(x:this) = {}",
            "        }",
            "    }",
            top=_text(
                "object s = {",
                "    type this",
                "    action poke(x:this) = {}",
                "}",
                "",
            ),
        ),
        [("a.y.push", "s.poke"), ("a.y.push", "target")],
        [("a.y.push", "a.y.s.poke")],
        id="the_name_is_a_locals_sort",
    ),
    # The decoy at the module's own level: the copy's member.
    pytest.param(
        _arr(
            "    action later = {}",
            *PLAIN_Y_CALLING_LATER,
            *Y_CONTINUED_WITH_LATER,
            top="",
        ),
        [("a.y.push", "a.later"), ("a.y.push", "target")],
        LATER_WRONG,
        id="the_decoy_is_the_modules_member",
    ),
    # A copy nested in the plain body, of a module whose own names the text does not
    # decide, is read from its row: only the plain body is read by its names.
    pytest.param(
        _arr(
            "    object y = {",
            *CALLS_LATER,
            "        instance i : inner(rng)",
            "    }",
            *Y_CONTINUED_WITH_LATER,
            top=LATER_DECOY + INNER_OF_UNDECIDED_NAMES,
        ),
        [("a.y.i.ipush", "target"), *LATER_LIVE],
        LATER_WRONG,
        id="holding_a_copy_of_a_module_of_undecided_names",
    ),
]

# The same, the object continued where no line of the plain body's level declares it:
# in the continuation of the object around it, in the module that copies the plain
# body's module, by a copied module, outside the module; or at its level, written
# after another declaration's body on one line.
PLAIN_BODIES_CONTINUED_ELSEWHERE = [
    pytest.param(
        _arr(
            "    object y = {",
            "        object z = {",
            "            action push(c:rng) = {",
            "                call later;",
            "                call target(c)",
            "            }",
            "        }",
            "    }",
            "    object y = { ...",
            "        object z = { ...",
            "            action later = {}",
            "        }",
            "    }",
        ),
        [("a.y.z.push", "later"), ("a.y.z.push", "target")],
        [("a.y.z.push", "a.y.z.later")],
        id="nested_and_continued_in_the_continuation_around_it",
    ),
    pytest.param(
        _arr(
            "    instantiate inner",
            *Y_CONTINUED_WITH_LATER,
            top=LATER_DECOY
            + _text(
                "module inner = {",
                "    object y = {",
                "        action push(c:byte) = {",
                "            call later;",
                "            call target(c)",
                "        }",
                "    }",
                "}",
                "",
            ),
        ),
        LATER_LIVE,
        LATER_WRONG,
        id="continued_in_the_module_that_copies_its_module",
    ),
    pytest.param(
        _arr(
            *PLAIN_Y_CALLING_LATER,
            "    instantiate cont",
            top=LATER_DECOY
            + _text("module cont = {", *Y_CONTINUED_WITH_LATER, "}", ""),
        ),
        LATER_LIVE,
        LATER_WRONG,
        id="continued_by_a_copied_module",
    ),
    pytest.param(
        _arr(
            *PLAIN_Y_CALLING_LATER,
            "    object z = { action q = {} } object y = { ...",
            "        action later = {}",
            "    }",
        ),
        LATER_LIVE,
        LATER_WRONG,
        id="continued_after_another_body_on_one_line",
    ),
    pytest.param(
        _arr(
            *PLAIN_Y_CALLING_LATER,
            copy=(
                COPY_A,
                "",
                "object a = { ...",
                "    object y = { ...",
                "        action later = {}",
                "    }",
                "}",
            ),
        ),
        LATER_LIVE,
        LATER_WRONG,
        id="continued_outside_the_module",
    ),
]

# A plain body whose own names the text does not decide (a ``type`` line, or a copy of
# a module of undecided names), beside a continuation of its object at its level:
# nothing written in it gives an edge. The module's own ``mpush`` gives its edge, so
# the copy is read. Each fixture, Ivy's edges, and the edges the stored build gives.
UNDECIDED_Y_CALLING_LATER = (
    "    object y = {",
    "        type t",
    *CALLS_LATER,
    "    }",
)
MODULE_PUSH = ("    action mpush(c:rng) = {", "        call target(c)", "    }")
UNDECIDED_LIVE = [("a.mpush", "target"), *LATER_LIVE]
UNDECIDED_KEPT = [("a.mpush", "target")]
UNDECIDED_PLAIN_BODIES_BESIDE_A_CONTINUATION = [
    pytest.param(
        _arr(*MODULE_PUSH, *UNDECIDED_Y_CALLING_LATER, *Y_CONTINUED_WITH_LATER),
        UNDECIDED_LIVE,
        UNDECIDED_KEPT,
        id="continued_after_it",
    ),
    pytest.param(
        _arr(*MODULE_PUSH, *Y_CONTINUED_WITH_LATER, *UNDECIDED_Y_CALLING_LATER),
        UNDECIDED_LIVE,
        UNDECIDED_KEPT,
        id="continued_before_it",
    ),
    pytest.param(
        _arr(
            *MODULE_PUSH,
            *UNDECIDED_Y_CALLING_LATER,
            *_section("specification", *Y_CONTINUED_WITH_LATER),
        ),
        UNDECIDED_LIVE,
        UNDECIDED_KEPT,
        id="the_continuation_in_a_section",
    ),
    pytest.param(
        _arr(
            *MODULE_PUSH,
            "    isolate y = {",
            "        type t",
            *CALLS_LATER,
            "    }",
            *Y_CONTINUED_WITH_LATER,
        ),
        UNDECIDED_LIVE,
        UNDECIDED_KEPT,
        id="an_isolate",
    ),
    # Undecided by the names of the module it copies, whose member ``ipush`` goes
    # unread with it.
    pytest.param(
        _arr(
            *MODULE_PUSH,
            "    object y = {",
            *CALLS_LATER,
            "        instantiate inner(rng)",
            "    }",
            *Y_CONTINUED_WITH_LATER,
            top=LATER_DECOY + INNER_OF_UNDECIDED_NAMES,
        ),
        [("a.y.ipush", "target"), *UNDECIDED_LIVE],
        UNDECIDED_KEPT,
        id="undecided_by_the_module_it_copies",
    ),
    # A nested ``z``, undecided beside its own continuation, in a plain ``y`` the text
    # decides.
    pytest.param(
        _arr(
            *MODULE_PUSH,
            "    object y = {",
            "        object z = {",
            "            type t",
            "            action push(c:rng) = {",
            "                call later;",
            "                call target(c)",
            "            }",
            "        }",
            "        object z = { ...",
            "            action later = {}",
            "        }",
            "    }",
        ),
        [("a.mpush", "target"), ("a.y.z.push", "later"), ("a.y.z.push", "target")],
        UNDECIDED_KEPT,
        id="nested_in_a_plain_body",
    ),
    # Its action, a monitor of a top-level action, a nested object and a nested copy:
    # none is read. The continuation's own ``pop`` is undecided with the plain body.
    pytest.param(
        _arr(
            *MODULE_PUSH,
            "    object y = {",
            "        type t",
            *CALLS_LATER,
            "        before ping {",
            "            call pong",
            "        }",
            "        object z = {",
            "            action zpush(c:rng) = {",
            "                call target(c)",
            "            }",
            "        }",
            "        instance i : inner(rng)",
            "    }",
            "    object y = { ...",
            "        action later = {}",
            "        action pop(c:rng) = {",
            "            call target(c)",
            "        }",
            "    }",
            top=LATER_DECOY
            + _text("action ping = {}", "", "action pong = {}", "")
            + _text(
                "module inner(r) = {",
                "    action ipush(c:r) = {",
                "        call target(c)",
                "    }",
                "}",
                "",
            ),
        ),
        [
            ("a.mpush", "target"),
            ("a.y.i.ipush", "target"),
            ("a.y.pop", "target"),
            ("a.y.push", "later"),
            ("a.y.push", "target"),
            ("a.y.z.zpush", "target"),
            ("ping", "pong"),
        ],
        UNDECIDED_KEPT,
        id="holding_a_monitor_an_object_and_a_copy",
    ),
]

# Plain bodies read by a name of their own. A name the body itself declares further
# down is its member, beside a continuation too. An undecided body with no
# continuation of its object declared at its level is read from its row's children,
# each a member (its own ``own`` here, never the decoy): with no continuation at
# all, with another object's at its level, with its own object's outside the module.
OWN_DECOY = _text("action own = {}", "")
UNDECIDED_Y_CALLING_OWN = (
    "    object y = {",
    "        type t",
    "        action push(c:rng) = {",
    "            call own;",
    "            call target(c)",
    "        }",
    "        action own = {}",
    "    }",
)
OWN_LIVE = [("a.y.push", "a.y.own"), ("a.y.push", "target")]
PLAIN_BODIES_KEEPING_THEIR_EDGES = [
    pytest.param(
        _arr(
            "    object y = {",
            "        action push(c:rng) = {",
            "            call fwd;",
            "            call target(c)",
            "        }",
            "        action fwd = {}",
            "    }",
            *Y_CONTINUED_WITH_LATER,
            top=_text("action fwd = {}", ""),
        ),
        [("a.y.push", "a.y.fwd"), ("a.y.push", "target")],
        id="a_name_declared_further_down_in_it",
    ),
    pytest.param(
        _arr(*UNDECIDED_Y_CALLING_OWN, top=OWN_DECOY),
        OWN_LIVE,
        id="undecided_with_no_continuation",
    ),
    pytest.param(
        _arr(
            *UNDECIDED_Y_CALLING_OWN,
            "    object z = {",
            "        action q = {}",
            "    }",
            "    object z = { ...",
            "        action r = {}",
            "    }",
            top=OWN_DECOY,
        ),
        OWN_LIVE,
        id="undecided_beside_another_objects_continuation",
    ),
    pytest.param(
        _arr(
            *UNDECIDED_Y_CALLING_OWN,
            top=OWN_DECOY,
            copy=(
                COPY_A,
                "",
                "object a = { ...",
                "    object y = { ...",
                "        action later = {}",
                "    }",
                "}",
            ),
        ),
        OWN_LIVE,
        id="undecided_and_continued_outside_the_module",
    ),
]

# A continuation of ``z`` written in plain ``y``, where only a later continuation of
# ``y`` declares ``z`` plainly: ``y``'s own body declares no ``z``, so Ivy names the
# member ``z.push``, under neither ``y`` nor the copy.
Z_CONTINUED_IN_PLAIN_Y = CONT_TOP + _text(
    "module arr(dom,rng) = {",
    "    object y = {",
    "        object z = { ...",
    "            action push(c:rng) = {",
    "                call target(c)",
    "            }",
    "        }",
    "    }",
    "    object y = { ...",
    "        object z = {",
    "            action helper = {}",
    "        }",
    "    }",
    "}",
    "",
    COPY_A,
)


class TestAPlainObjectInAModulesBody:
    """A plain object in a module's body is read by the names its own body declares.

    Ivy's parser hands a plain ``object y = {`` or ``isolate y = {`` body the
    dictionary of the names that body declares, a name declared further down in it
    included, and nothing else: a ``...`` continuation of ``y`` adds its names
    afterwards, wherever it is written, so a name only a continuation declares is no
    member in the plain body and resolves as any name written in the copy does. Tier
    1 files every one of those names under the copy's ``y`` row. The stored build
    reads a plain body whose own names the text decides by those names, at every
    level. Where the text does not decide them and a continuation of ``y`` stands at
    the body's own level, it gives the body no edge: a missing edge, never a wrong
    one. An undecided body with no continuation of its object declared at its level
    is read from its row's children, each a member: where its object is continued
    elsewhere, a name only that continuation declares is among them, and a call to
    it in the body is the continuation's member's on the stored build alone.
    """

    @pytest.mark.parametrize(
        "source,live,wrong",
        PLAIN_BODIES_BESIDE_A_CONTINUATION + PLAIN_BODIES_CONTINUED_ELSEWHERE,
    )
    def test_both_builds_give_ivys_edges(self, tmp_path, source, live, wrong):
        root = write_texts(tmp_path, {"m.ivy": source})
        # Ivy's edges first: a change in Ivy's reading of a fixture shows here.
        assert _named_edges(calls_of(build_live(root, {}))) == set(live)
        stored = _named_edges(calls_of(build_stored(root, {})))
        # No name another body gives the object is the plain body's member.
        assert not set(wrong) & stored, stored
        assert stored == set(live)

    @pytest.mark.parametrize(
        "source,live,kept", UNDECIDED_PLAIN_BODIES_BESIDE_A_CONTINUATION
    )
    def test_an_undecided_body_beside_a_continuation_gives_no_edge(
        self, tmp_path, source, live, kept
    ):
        root = write_texts(tmp_path, {"m.ivy": source})
        assert _named_edges(calls_of(build_live(root, {}))) == set(live)
        stored = _named_edges(calls_of(build_stored(root, {})))
        # No stored edge is one Ivy does not give.
        assert stored <= set(live), stored - set(live)
        # The copy is read (its own member keeps its edge) and the plain body is not.
        assert stored == set(kept)

    @pytest.mark.parametrize("source,live", PLAIN_BODIES_KEEPING_THEIR_EDGES)
    def test_a_plain_body_keeps_ivys_edges(self, tmp_path, source, live):
        root = write_texts(tmp_path, {"m.ivy": source})
        assert _named_edges(calls_of(build_live(root, {}))) == set(live)
        # Each fixture's edges are named: an unread body cannot pass as equal.
        assert _named_edges(calls_of(build_stored(root, {}))) == set(live)

    def test_a_continuation_written_in_a_plain_body_keeps_ivys_edge(self, tmp_path):
        root = write_texts(tmp_path, {"m.ivy": Z_CONTINUED_IN_PLAIN_Y})
        live = {("z.push", "target")}
        assert _named_edges(calls_of(build_live(root, {}))) == live
        # The continuation's rows are those on the copy's line under ``z`` alone: the
        # plain body's own names hold no ``z``.
        assert _named_edges(calls_of(build_stored(root, {}))) == live
