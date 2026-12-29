"""Hover and definition at a method call whose sort a lexer scan declared.

A lexer scan gives an instance its own row and none of its module's members, and a
struct's fields no row. At a method call whose receiver's sort is declared in a file
no request has parsed, the walk knows the sort and finds no row for the next name, a
field of the chain or the call's member. Hover and go-to-definition then parse a
file that declares the sort, wait for it, and take the step again, file after file
until a member row holds the name. When no row of any kind holds the name even then,
they answer the sort's own row, and hover says no declaration of the member was
found.

That parse is for the walk alone: its rows are kept apart from the index, which goes
on holding the file's lexer scan, so the index's own lookup gives no row of the
member after the request either. A file the index has parsed itself (opened, saved)
is read by the index's rows.

Where a test shows the member's row absent before the request, the parse it then
observes is the request's own. Most calls' files declare a decoy of the member's
name, the row a lookup by the bare name ranks first: the answer where nothing is
resolved.
"""

from __future__ import annotations

import logging
import re
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import ivy.ivy_ast  # noqa: F401
import pytest
from lsprotocol import types as lsp

from ivy_lsp.core.indexer.include_resolver import IncludeResolver
from ivy_lsp.core.indexer.workspace_indexer import SymbolLocation, WorkspaceIndexer
from ivy_lsp.core.parsing.parser_session import IvyParserWrapper
from ivy_lsp.core.parsing.symbols import iter_qualified_rows
from ivy_lsp.infra.config import reset_config
from ivy_lsp.infra.utils.scope_ranking import FileScope
from ivy_lsp.infra.utils.symbol_resolver import ensure_deep_parsed
from ivy_lsp.lsp.navigation.hover import format_hover_content
from ivy_lsp.lsp.navigation.method_call_rows import method_call_rows
from tests.helpers.navigation_requests import (
    as_locations,
    cursor_at,
    definition_at,
    hover_text,
    word_rows,
)

pytestmark = pytest.mark.unit

_INDEXER_LOGGER = "ivy_lsp.core.indexer.deep_indexer"

MODULES = """#lang ivy1.7

module arr(dom,rng) = {
    type this
    action append(a:this, c:rng) returns (a:this)
}

module arr_t(dom,rng) = {
    type t
    action append(a:t, c:rng) returns (a:t)
}
"""

# The declaring file reads its modules itself, so its own parse expands each
# instance.
DECLARES = """#lang ivy1.7

include mod

type pos
type byte

instance stream_data : arr(pos,byte)
instance tdata : arr_t(pos,byte)

object leaf = {
    type this
    action poke(x:this, y:byte)
}

object holder = {
    type this = struct {
        q : leaf
    }
}
"""

# The same file leaning on its includer for the modules: its own parse gives each
# instance alone, with none of its module's members, and still its struct's field.
LEANS = DECLARES.replace("include mod\n\n", "", 1)

# The same file ending in a text Ivy's parser rejects.
REJECTED = DECLARES + "\nobject broken = {\n    action\n"

CALLS = """#lang ivy1.7

include lib

object decoy = {
    function append(c:byte) : byte
    action poke(y:byte)
}

individual sv : stream_data

object user = {
    action by_formal(s:stream_data, c:byte) returns (r:stream_data) = {
        r := s.append(c)
    }
    action by_tsort(x:tdata.t, c:byte) = {
        x := x.append(c)
    }
    action by_field(h:holder, y:byte) = {
        call h.q.poke(y)
    }
    action by_state(c:byte) = {
        sv := sv.append(c)
    }
}
"""

# The calls' file reading the modules itself, before the file that leans on it.
CALLS_WITH_MODULES = CALLS.replace("include lib\n", "include mod\ninclude lib\n", 1)

# The calls' file with no include: the sorts it names are declared only in a file
# outside its file scope.
CALLS_ALONE = CALLS.replace("include lib\n\n", "type byte\n\n", 1)

FORMAL = "r := s.append(c)"
TSORT = "x := x.append(c)"
FIELD = "call h.q.poke(y)"
STATE = "sv := sv.append(c)"


@pytest.fixture(autouse=True)
def _fresh_config():
    reset_config()
    yield
    reset_config()


class _CountingParser:
    """Ivy's parser, recording the name of each file it is asked to parse.

    *hold* names a file whose parse waits, once entered, until ``release`` is set:
    two requests for it then overlap. With *hold_again* false only its first parse
    waits, so another parse of the file can end while the first is held. *refuse*
    names a file whose first parse is refused as the parser's lock refuses one it
    could not take in time.
    """

    def __init__(
        self,
        hold: Optional[str] = None,
        refuse: Optional[str] = None,
        hold_again: bool = True,
    ) -> None:
        self.wrapped = IvyParserWrapper()
        self.hold = hold
        self.hold_again = hold_again
        self.refuse = refuse
        self.parsed: List[str] = []
        self.entered = threading.Event()
        self.entered_again = threading.Event()
        self.release = threading.Event()

    def parse(self, source: str, filename: str):
        return self._parse(self.wrapped.parse, source, filename)

    def parse_labels_apart(self, source: str, filename: str):
        return self._parse(self.wrapped.parse_labels_apart, source, filename)

    def _parse(self, real, source: str, filename: str):
        name = Path(filename).name
        self.parsed.append(name)
        if name == self.refuse:
            self.refuse = None
            raise TimeoutError("the parser's lock was not acquired in time")
        if name == self.hold:
            again = self.entered.is_set()
            (self.entered_again if again else self.entered).set()
            if self.hold_again or not again:
                self.release.wait(10)
        return real(source, filename)

    def __getattr__(self, name: str):
        return getattr(self.wrapped, name)


class _AskedIndexer:
    """An indexer recording each file a request asks to have parsed.

    ``asked`` names the files asked for the walk alone, in order; ``opened`` those
    asked of the index itself, which a request asks for its cursor's file.
    ``watched`` is set when the file named *watch* is asked for the walk: the
    request has then walked the rows as they stood and is about to wait for that
    file.
    """

    def __init__(self, indexer: WorkspaceIndexer, watch: Optional[str] = None) -> None:
        self.indexer = indexer
        self.watch = watch
        self.asked: List[str] = []
        self.opened: List[str] = []
        self.watched = threading.Event()

    def parse_for_navigation(self, filepath: str) -> bool:
        name = Path(filepath).name
        self.asked.append(name)
        if name == self.watch:
            self.watched.set()
        return self.indexer.parse_for_navigation(filepath)

    def deep_parse_on_demand(self, filepath: str) -> bool:
        self.opened.append(Path(filepath).name)
        return self.indexer.deep_parse_on_demand(filepath)

    def __getattr__(self, name: str):
        return getattr(self.indexer, name)


class _Library:
    """A library lookup recording each name it is asked for, answering *rows*."""

    def __init__(self, rows: list) -> None:
        self.rows = rows
        self.asked: List[str] = []

    def find(self, name: str, filepath: str, suffixes: bool = True) -> list:
        self.asked.append(name)
        return self.rows


def _workspace(
    root: Path,
    lib: str,
    calls: str = CALLS,
    parser: Optional[_CountingParser] = None,
    more: Optional[Dict[str, str]] = None,
) -> Tuple[WorkspaceIndexer, Path, Path]:
    """Index a calls' file beside the file that declares its sorts.

    Args:
        root: A folder to make and index.
        lib: The text of ``lib.ivy``, the declaring file.
        calls: The text of ``main.ivy``, the calls' file.
        parser: The parser the indexer reads through; Ivy's by default.
        more: Other files of the workspace, by name.

    Returns:
        The indexer, ``main.ivy`` and ``lib.ivy``. No request has been made, so
        every file holds its lexer scan's rows.
    """
    root.mkdir()
    files = {"mod.ivy": MODULES, "lib.ivy": lib, "main.ivy": calls, **(more or {})}
    for name, text in files.items():
        (root / name).write_text(text)
    indexer = WorkspaceIndexer(
        str(root), parser or IvyParserWrapper(), IncludeResolver(str(root))
    )
    indexer.index_workspace()
    return indexer, root / "main.ivy", root / "lib.ivy"


def _alone(root: Path, text: str) -> Tuple[WorkspaceIndexer, Path]:
    """Index *text* as ``a.ivy``, the one file of a new folder *root*."""
    root.mkdir()
    path = root / "a.ivy"
    path.write_text(text)
    indexer = WorkspaceIndexer(
        str(root), IvyParserWrapper(), IncludeResolver(str(root))
    )
    indexer.index_workspace()
    return indexer, path


def _rows(indexer, name: str, path: Optional[Path] = None) -> list:
    """The rows the index holds by *name*, those of file *path* when given."""
    rows = list(indexer.lookup_symbol(name) or [])
    return rows if path is None else [r for r in rows if Path(r.filepath) == path]


def _kept(indexer, name: str, path: Path) -> list:
    """The rows of qualified *name* among those kept for the walk from *path*.

    Each row's own name is read whole. Empty when the file was not parsed for the
    walk alone, and on an indexer that has no such parse.
    """
    return [
        SymbolLocation(symbol=row, filepath=str(path), range=row.range)
        for qualified, row in iter_qualified_rows(_kept_rows(indexer, path) or [])
        if qualified == name
    ]


def _kept_rows(indexer, path: Path) -> Optional[list]:
    """The rows kept for the walk from *path*, or None; None too with no such parse."""
    reader = getattr(indexer, "navigation_rows", None)
    return reader(str(path)) if reader is not None else None


def _one(indexer, name: str, path: Path):
    """The one row of qualified *name* in file *path*, as the walk reads the file.

    The file's rows kept for the walk when it was parsed for the walk alone, else
    the rows the index holds for it.
    """
    if _kept_rows(indexer, path) is None:
        rows = _rows(indexer, name, path)
    else:
        rows = _kept(indexer, name, path)
    assert len(rows) == 1, (name, path.name, rows)
    return rows[0]


def _no_declaration(member: str) -> str:
    """The line hover adds when the sort's own row answers for *member*."""
    return f"*Member `{member}` of this sort: no declaration of it was found*"


def _hover_at(indexer, path: Path, at: lsp.Position) -> str:
    return hover_text(indexer, path, at.line, at.character)


class TestAnInstancesMember:
    """An instance's member, its ``instance`` line in a file only scanned."""

    def test_definition_lists_the_instances_member(self, tmp_path):
        indexer, main, lib = _workspace(tmp_path / "w", DECLARES)
        assert _rows(indexer, "stream_data.append") == []
        answer = definition_at(indexer, main, cursor_at(CALLS, FORMAL, "append"))
        member = _one(indexer, "stream_data.append", lib)
        assert answer == as_locations([member])
        # The parse was for the walk: the index holds no row of the member still.
        assert _rows(indexer, "stream_data.append") == []
        # The member's row sits on its `instance` line, where the sort's own row is:
        # a location cannot tell the member from the sort, and hover's text does.
        instance = DECLARES.split("\n").index("instance stream_data : arr(pos,byte)")
        assert member.range[0] == instance

    def test_hover_shows_the_instances_member(self, tmp_path):
        indexer, main, lib = _workspace(tmp_path / "w", DECLARES)
        assert _rows(indexer, "stream_data.append") == []
        value = _hover_at(indexer, main, cursor_at(CALLS, FORMAL, "append"))
        member = _one(indexer, "stream_data.append", lib)
        assert value == format_hover_content(member.symbol)
        assert "a:stream_data, c:byte" in value
        assert _no_declaration("append") not in value

    def test_a_sort_with_no_row_of_its_own_is_read_through_its_instance(self, tmp_path):
        # `x:tdata.t`: the scan holds no row of `tdata.t`. The nearest enclosing
        # name that has one, `tdata`, names the file to parse.
        indexer, main, lib = _workspace(tmp_path / "w", DECLARES)
        assert _rows(indexer, "tdata.t") == []
        assert _rows(indexer, "tdata.append") == []
        at = cursor_at(CALLS, TSORT, "append")
        answer = definition_at(indexer, main, at)
        member = _one(indexer, "tdata.append", lib)
        assert answer == as_locations([member])
        value = _hover_at(indexer, main, at)
        assert value == format_hover_content(member.symbol)
        assert "a:tdata.t, c:byte" in value

    def test_a_state_variables_call_reads_its_sorts_file(self, tmp_path):
        # `sv := sv.append(c)`, no receiver: `sv` is a state variable of the calls'
        # file, and its sort's member waits for the declaring file's parse.
        indexer, main, lib = _workspace(tmp_path / "w", DECLARES)
        assert _rows(indexer, "stream_data.append") == []
        at = cursor_at(CALLS, STATE, "append")
        answer = definition_at(indexer, main, at)
        member = _one(indexer, "stream_data.append", lib)
        assert answer == as_locations([member])
        assert _hover_at(indexer, main, at) == format_hover_content(member.symbol)


class TestAStructFieldsStep:
    """A field of the chain, declared by a struct of a file only scanned."""

    def test_definition_steps_through_the_field(self, tmp_path):
        indexer, main, lib = _workspace(tmp_path / "w", DECLARES)
        assert _rows(indexer, "holder.q") == []
        answer = definition_at(indexer, main, cursor_at(CALLS, FIELD, "poke"))
        # The member of the field's sort alone, without the decoy's row.
        assert answer == as_locations([_one(indexer, "leaf.poke", lib)])
        assert len(_kept(indexer, "holder.q", lib)) == 1
        assert _rows(indexer, "holder.q") == []

    def test_hover_shows_the_member_of_the_fields_sort(self, tmp_path):
        indexer, main, lib = _workspace(tmp_path / "w", DECLARES)
        assert _rows(indexer, "holder.q") == []
        value = _hover_at(indexer, main, cursor_at(CALLS, FIELD, "poke"))
        assert value == format_hover_content(_one(indexer, "leaf.poke", lib).symbol)
        assert "x:leaf" in value

    def test_the_cursor_on_the_field_lists_the_field(self, tmp_path):
        indexer, main, lib = _workspace(tmp_path / "w", DECLARES)
        assert _rows(indexer, "holder.q") == []
        answer = definition_at(indexer, main, cursor_at(CALLS, FIELD, "q"))
        assert answer == as_locations([_one(indexer, "holder.q", lib)])


class TestTheSortsOwnRow:
    """No row holds the name after the parse: the sort's own row, marked on hover."""

    def test_definition_lists_the_instances_row(self, tmp_path):
        indexer, main, lib = _workspace(tmp_path / "w", LEANS, CALLS_WITH_MODULES)
        assert _rows(indexer, "stream_data.append") == []
        assert _rows(indexer, "holder.q") == []
        answer = definition_at(
            indexer, main, cursor_at(CALLS_WITH_MODULES, FORMAL, "append")
        )
        # The file was parsed for the walk (its struct's field has its row
        # there) and its instance still holds no member.
        assert len(_kept(indexer, "holder.q", lib)) == 1
        assert _kept(indexer, "stream_data.append", lib) == []
        assert answer == as_locations([_one(indexer, "stream_data", lib)])

    def test_hover_shows_the_instance_and_says_no_declaration_was_found(self, tmp_path):
        indexer, main, lib = _workspace(tmp_path / "w", LEANS, CALLS_WITH_MODULES)
        assert _rows(indexer, "stream_data.append") == []
        value = _hover_at(
            indexer, main, cursor_at(CALLS_WITH_MODULES, FORMAL, "append")
        )
        marker = _no_declaration("append")
        assert marker in value
        instance = _one(indexer, "stream_data", lib)
        assert value.replace("\n" + marker, "", 1) == format_hover_content(
            instance.symbol
        )
        assert _kept(indexer, "stream_data.append", lib) == []

    def test_a_sort_with_no_row_of_its_own_answers_its_instance(self, tmp_path):
        # `x:tdata.t`: after the parse neither `tdata.t` nor `tdata.append` has a
        # row, so `tdata`'s row answers, and the marker names the member.
        indexer, main, lib = _workspace(tmp_path / "w", LEANS, CALLS_WITH_MODULES)
        at = cursor_at(CALLS_WITH_MODULES, TSORT, "append")
        answer = definition_at(indexer, main, at)
        assert len(_kept(indexer, "holder.q", lib)) == 1
        assert _kept(indexer, "tdata.t", lib) == []
        assert _kept(indexer, "tdata.append", lib) == []
        assert answer == as_locations([_one(indexer, "tdata", lib)])
        assert _no_declaration("append") in _hover_at(indexer, main, at)

    def test_a_file_ivys_parser_rejects_answers_the_sorts_row_and_logs_it(
        self, tmp_path, caplog
    ):
        # The calls' file includes the rejected one, so its own parse fails too:
        # both keep their lexer scan's rows. The failed parse for the walk is
        # logged once, for the two requests.
        indexer, main, lib = _workspace(tmp_path / "w", REJECTED)
        assert _rows(indexer, "stream_data.append") == []
        at = cursor_at(CALLS, FORMAL, "append")
        with caplog.at_level(logging.INFO, logger=_INDEXER_LOGGER):
            answer = definition_at(indexer, main, at)
            value = _hover_at(indexer, main, at)
        assert answer == as_locations([_one(indexer, "stream_data", lib)])
        assert _no_declaration("append") in value
        assert _kept_rows(indexer, lib) is None
        failed = re.compile(
            r"On-demand deep parse failed: (\S+) \(\d+\.\d\d s, for navigation\)"
        )
        names = [m.group(1) for m in map(failed.fullmatch, caplog.messages) if m]
        assert names == ["lib.ivy"]


# Only a variant of the sort declares the member. Ivy rejects the call, so the
# variant's member is no member of the sort either.
VARIANT_ALONE = """#lang ivy1.7

type byte

object decoy = {
    action handle
}

object frame = {
    type this
    object ack = {
        variant this of frame = struct {
            n : byte
        }
        action handle(f:this)
    }
}

object user = {
    action go = {
        var f : frame;
        call f.handle
    }
}
"""


class TestAVariantsMemberAlone:
    """A member only a variant declares is no member of the sort: its own row."""

    def test_the_sorts_own_row_answers_never_the_variants(self, tmp_path):
        indexer, path = _alone(tmp_path / "w", VARIANT_ALONE)
        at = cursor_at(VARIANT_ALONE, "call f.handle", "handle")
        answer = definition_at(indexer, path, at)
        assert len(_rows(indexer, "frame.ack.handle", path)) == 1
        assert _rows(indexer, "frame.handle") == []
        assert answer == as_locations([_one(indexer, "frame", path)])
        assert _no_declaration("handle") in _hover_at(indexer, path, at)


# `s.m` is an object: a row holds the name, and it declares no member. Ivy finds no
# member of `s` named `m`, and navigation answers by the word, with no marker.
ANOTHER_KIND = """#lang ivy1.7

type byte

object s = {
    type this
    object m = {
        type t
    }
}

object user = {
    action go(v:s) = {
        call v.m
    }
}
"""

# The same with no `m` anywhere: no row of any kind holds the name.
NO_ROW = ANOTHER_KIND.replace("    object m = {\n        type t\n    }\n", "", 1)

# `o.m` is an object beside the sort `o.t`: a row holds the name there, where Ivy
# looks second.
BESIDE = """#lang ivy1.7

type byte

object o = {
    type t
    object m = {
        type u
    }
}

object user = {
    action go(v:o.t) = {
        call v.m
    }
}
"""

NO_ROW_BESIDE = BESIDE.replace("    object m = {\n        type u\n    }\n", "", 1)

# The text where an object holds the member's name, the same text without it, the
# object's name and the receiver's sort.
OTHER_KINDS = [
    pytest.param(ANOTHER_KIND, NO_ROW, "s.m", "s", id="as_the_sorts_own"),
    pytest.param(BESIDE, NO_ROW_BESIDE, "o.m", "o.t", id="beside_the_sort"),
]


class TestARowOfAnotherKind:
    """The sort's own row answers only when no row of any kind holds the name."""

    @pytest.mark.parametrize("held,unheld,holder,sort", OTHER_KINDS)
    def test_an_object_named_as_the_member_keeps_the_words_answer(
        self, tmp_path, held, unheld, holder, sort
    ):
        assert unheld != held
        indexer, path = _alone(tmp_path / "held", held)
        at = cursor_at(held, "call v.m", "m")
        answer = definition_at(indexer, path, at)
        rows = word_rows(indexer, path, at)
        assert [row.symbol.decl_keyword for row in _rows(indexer, holder)] == ["object"]
        assert rows, "the word's lookup lists no row"
        assert answer == as_locations(rows)
        assert _no_declaration("m") not in _hover_at(indexer, path, at)
        # The control: with no row of the name at all, the sort's own row, marked.
        bare, none = _alone(tmp_path / "unheld", unheld)
        at = cursor_at(unheld, "call v.m", "m")
        answer = definition_at(bare, none, at)
        assert answer == as_locations([_one(bare, sort, none)])
        assert _no_declaration("m") in _hover_at(bare, none, at)


# A struct in a third file, its field's sort an instance `lib.ivy` declares: the
# field's row and the member's row each wait for their own file's parse.
STRUCTS = """#lang ivy1.7

include lib

type pkt = struct {
    payload : stream_data
}
"""

CALLS_THROUGH_A_STRUCT = """#lang ivy1.7

include structs

object decoy = {
    function append(c:byte) : byte
}

object user = {
    action by_chain(p:pkt, c:byte) = {
        var q := p.payload.append(c)
    }
}
"""

CHAIN = "var q := p.payload.append(c)"

# A struct whose field's sort Ivy instantiates from its library.
VECTORS = """#lang ivy1.7

type t

type tparams = struct {
    items : vector[t]
}
"""

CALLS_A_VECTOR = """#lang ivy1.7

include lib

object decoy = {
    action append(c:t)
}

object user = {
    action by_vector(tp:tparams, x:t) = {
        call tp.items.append(x)
    }
}
"""

VECTOR = "call tp.items.append(x)"

# An object one file declares and another continues (`...`). The file that
# continues it writes no declaration of `packet` itself, so Ivy's parser names the
# nested object by its whole dotted name: a top-level row `packet.quic_packet` of
# that file, its struct's fields and its actions nested under it.
OWNER = """#lang ivy1.7

type pos
type byte

object tok = {
    type this = struct {
        len : pos
    }
}

object packet = {
    type this
}
"""

REOPENS = """#lang ivy1.7

include owner

object packet = {
    ...

    object quic_packet = {
        variant this of packet = struct {
            ptype : pos,
            token : tok
        }
        action long(pkt:this, y:byte)
    }
}
"""

# A second file re-opening the same object: one more row of the sort in the scope.
REOPENS_AGAIN = """#lang ivy1.7

include reopens

object packet = {
    ...

    object quic_packet = {
        ...

        action short(pkt:this, y:byte)
    }
}
"""

# A decoy of each member's name before the calls: the rows a lookup by the word
# ranks first.
CALLS_REOPENED = """#lang ivy1.7

include again

object decoy = {
    type this = struct {
        ptype : pos,
        len : pos
    }
    action long(y:byte)
    action far(y:byte)
}

object user = {
    action go(pkt:packet.quic_packet, y:byte) = {
        var x := pkt.ptype;
        var n := pkt.token.len;
        call pkt.long(y);
        call pkt.far(y);
        call pkt.gone(y)
    }
}
"""

PTYPE = "var x := pkt.ptype;"
THROUGH_TOKEN = "var n := pkt.token.len;"
LONG = "call pkt.long(y);"
FAR = "call pkt.far(y);"
GONE = "call pkt.gone(y)"

# A file outside the calls' file scope that continues the same object: the calls'
# file reaches it through no include, and it includes none of the calls' files but
# the object's owner.
ELSEWHERE = """#lang ivy1.7

include owner

object packet = {
    ...

    object quic_packet = {
        ...

        action far(pkt:this, y:byte)
    }
}
"""


def _reopened(
    root: Path,
    parser: Optional[_CountingParser] = None,
    more: Optional[Dict[str, str]] = None,
):
    """Index the re-opened object's four files; give the indexer and their paths."""
    root.mkdir()
    files = {
        "owner.ivy": OWNER,
        "reopens.ivy": REOPENS,
        "again.ivy": REOPENS_AGAIN,
        "main.ivy": CALLS_REOPENED,
        **(more or {}),
    }
    for name, text in files.items():
        (root / name).write_text(text)
    indexer = WorkspaceIndexer(
        str(root), parser or IvyParserWrapper(), IncludeResolver(str(root))
    )
    indexer.index_workspace()
    return indexer, root / "main.ivy", root / "reopens.ivy", root / "again.ivy"


def _continued_objects(indexer, member: str, reopens: Path):
    """The continued object's row of *member* in ``reopens.ivy``, as the walk reads it.

    Among the rows kept for the walk when the file was parsed for the walk alone;
    else the index's, which its lookup gives by the bare name and not by the
    qualified one.
    """
    rows = _kept(indexer, f"packet.quic_packet.{member}", reopens) or _rows(
        indexer, member, reopens
    )
    assert len(rows) == 1, (member, rows)
    return rows[0]


# A field read and an action call through the continued object's sort, with the
# file that continues it parsed first or left to the request. The scan gives a
# struct's field no row, so the request parses the file for it. The scan nests an
# action's row, which the walk reaches with no parse: that case has its own test,
# `test_an_action_the_scan_nests_is_reached_as_it_stands`.
DECLARED_MEMBERS = [
    pytest.param(PTYPE, "ptype", True, id="field-parsed"),
    pytest.param(PTYPE, "ptype", False, id="field-scanned"),
    pytest.param(LONG, "long", True, id="action-parsed"),
]


class TestAnObjectReopenedInAnotherFile:
    """A member under a row whose own name is dotted is the member that answers.

    The indexer's lookup of a qualified name reaches no row at or under a top-level
    row whose own name is dotted. The walk reads each row's own name whole, as the
    stored build reads it, so it names such a member, its file parsed before the
    request or by it, and never the namesake a lookup by the bare word ranks first.
    The sort's own row answers only when no row of the file scope declares the name.
    """

    def test_the_parse_names_the_nested_object_by_its_whole_name(self, tmp_path):
        # The premise: after its file's parse the nested object is a top-level row
        # named whole, and the indexer's lookup reaches neither it nor its field.
        indexer, _main, reopens, _again = _reopened(tmp_path / "w")
        assert len(_rows(indexer, "packet.quic_packet", reopens)) == 1
        ensure_deep_parsed(indexer, str(reopens))
        names = [row.name for row in indexer.get_symbols(str(reopens))]
        assert "packet.quic_packet" in names and "packet" not in names
        assert _rows(indexer, "packet.quic_packet", reopens) == []
        assert _rows(indexer, "packet.quic_packet.ptype") == []
        assert len(_rows(indexer, "ptype", reopens)) == 1

    @pytest.mark.parametrize("statement,member,parsed_first", DECLARED_MEMBERS)
    def test_a_declared_member_answers_alone(
        self, tmp_path, statement, member, parsed_first
    ):
        indexer, main, reopens, again = _reopened(tmp_path / "w")
        if parsed_first:
            ensure_deep_parsed(indexer, str(reopens))
            ensure_deep_parsed(indexer, str(again))
        at = cursor_at(CALLS_REOPENED, statement, member)
        answer = definition_at(indexer, main, at)
        value = _hover_at(indexer, main, at)
        # The file is read as parsed: by the index before the request, or for the
        # walk alone by the request.
        assert parsed_first == (_kept_rows(indexer, reopens) is None)
        # The calls' file declares a decoy of the name; the walk's answer is the
        # continued object's member alone.
        assert _rows(indexer, member, main)
        own = _continued_objects(indexer, member, reopens)
        assert answer == as_locations([own])
        assert value == format_hover_content(own.symbol)

    def test_a_field_under_the_dotted_row_is_walked_through(self, tmp_path):
        # `pkt.token.len`: `token` is a field of the continued object's struct, a
        # row under the row named whole; its sort's own field is the call's member.
        indexer, main, reopens, _again = _reopened(tmp_path / "w")
        assert _rows(indexer, "tok.len") == []
        owner = main.parent / "owner.ivy"
        member = cursor_at(CALLS_REOPENED, THROUGH_TOKEN, "len")
        answer = definition_at(indexer, main, member)
        assert answer == as_locations([_one(indexer, "tok.len", owner)])
        assert _hover_at(indexer, main, member) == format_hover_content(
            _one(indexer, "tok.len", owner).symbol
        )
        # The cursor on the field answers the field, the row under the dotted name.
        field = _continued_objects(indexer, "token", reopens)
        on_field = cursor_at(CALLS_REOPENED, THROUGH_TOKEN, "token")
        assert definition_at(indexer, main, on_field) == as_locations([field])

    @pytest.mark.parametrize("parsed", [False, True], ids=["scanned", "parsed"])
    def test_a_row_outside_the_file_scope_is_no_member(self, tmp_path, parsed):
        # `elsewhere.ivy` continues the object and declares `far`, and the calls'
        # file does not reach it: scanned (a nested row the lookup gives) or parsed
        # (a row under the dotted name), it is no row of the walk and is never
        # asked for. No row of the file scope declares `far`, so the sort's own
        # row answers.
        indexer, main, reopens, _again = _reopened(
            tmp_path / "w", more={"elsewhere.ivy": ELSEWHERE}
        )
        elsewhere = main.parent / "elsewhere.ivy"
        assert not FileScope.of(indexer, str(main)).contains(str(elsewhere))
        if parsed:
            ensure_deep_parsed(indexer, str(elsewhere))
        # The scan's top-level row is `packet`; the parse's is named whole.
        whole = ["." in row.name for row in indexer.get_symbols(str(elsewhere))]
        assert whole and all(whole) is parsed and any(whole) is parsed
        outside = [
            name
            for name, _row in iter_qualified_rows(indexer.get_symbols(str(elsewhere)))
        ]
        assert "packet.quic_packet.far" in outside
        recorder = _AskedIndexer(indexer)
        at = cursor_at(CALLS_REOPENED, FAR, "far")
        answer = definition_at(recorder, main, at)
        assert "elsewhere.ivy" not in recorder.asked
        found = answer if isinstance(answer, list) else [answer]
        assert {each.uri for each in found} == {reopens.as_uri()}
        assert _no_declaration("far") in _hover_at(indexer, main, at)

    def test_an_action_the_scan_nests_is_reached_as_it_stands(self, tmp_path):
        # On the scan the action's row nests under `packet`, then `quic_packet`:
        # the walk reaches it, the member answers alone and no file is asked for.
        indexer, main, reopens, _again = _reopened(tmp_path / "w")
        recorder = _AskedIndexer(indexer)
        at = cursor_at(CALLS_REOPENED, LONG, "long")
        answer = definition_at(recorder, main, at)
        assert recorder.asked == [] and set(recorder.opened) == {"main.ivy"}
        assert answer == as_locations(
            [_one(indexer, "packet.quic_packet.long", reopens)]
        )

    def test_a_member_no_row_declares_answers_the_sorts_own_row(self, tmp_path):
        # The control: `gone` is declared nowhere, so the sort's own row answers,
        # the row named whole included, and never the object that owns it.
        indexer, main, reopens, again = _reopened(tmp_path / "w")
        ensure_deep_parsed(indexer, str(reopens))
        ensure_deep_parsed(indexer, str(again))
        at = cursor_at(CALLS_REOPENED, GONE, "gone")
        answer = definition_at(indexer, main, at)
        sort_rows = [
            row
            for path in (reopens, again)
            for row in indexer.get_symbols(str(path))
            if row.name == "packet.quic_packet"
        ]
        assert len(sort_rows) == 1, [row.name for row in sort_rows]
        assert answer is not None
        found = answer if isinstance(answer, list) else [answer]
        assert sorted((each.uri, each.range.start.line) for each in found) == sorted(
            (Path(row.file_path).as_uri(), row.range[0]) for row in sort_rows
        )
        assert _no_declaration("gone") in _hover_at(indexer, main, at)

    def test_a_step_asks_for_each_file_that_declares_the_sort_once(self, tmp_path):
        # Two files of the scope hold a row of the sort on the scan. A member no
        # row declares has both asked for, each once, and never the file of the
        # object that owns the sort: its own row is still found, named whole. The
        # two rank alike (both in the calls' folder and in its file scope), so
        # the ranking's last key, the path, orders them.
        indexer, main, _reopens, _again = _reopened(tmp_path / "w")
        recorder = _AskedIndexer(indexer)
        definition_at(recorder, main, cursor_at(CALLS_REOPENED, GONE, "gone"))
        assert recorder.asked == ["again.ivy", "reopens.ivy"]

    def test_a_member_the_first_file_lacks_is_found_in_the_next(self, tmp_path):
        # `ptype` is declared by the second of the two files asked for (the two
        # rank alike and the path orders them, as in the test above): the first
        # file's parse gives no row of it, and the request goes on to the next.
        indexer, main, reopens, _again = _reopened(tmp_path / "w")
        assert _rows(indexer, "ptype", reopens) == []
        recorder = _AskedIndexer(indexer)
        at = cursor_at(CALLS_REOPENED, PTYPE, "ptype")
        answer = definition_at(recorder, main, at)
        assert recorder.asked == ["again.ivy", "reopens.ivy"]
        assert answer == as_locations([_continued_objects(indexer, "ptype", reopens)])

    def test_no_file_is_asked_for_once_a_member_row_holds_the_name(self, tmp_path):
        # The field's file is parsed: the walk names the field under the row named
        # whole, so the other file that declares the sort is not asked for.
        indexer, main, reopens, _again = _reopened(tmp_path / "w")
        ensure_deep_parsed(indexer, str(reopens))
        recorder = _AskedIndexer(indexer)
        definition_at(recorder, main, cursor_at(CALLS_REOPENED, PTYPE, "ptype"))
        assert recorder.asked == [], recorder.asked


# An instance `client` whose module declares `ep`, and a struct sort `holder` with a
# field `ep`; the calls' file declares a state variable `client` of sort `holder`.
# A member row holds the call's exact name `client.ep` once this file is parsed; the
# scan gives neither the instance's member nor the field a row.
EXACT_NAME = """#lang ivy1.7

type ep_t

module endpoint_m = {
    individual ep : ep_t
}

object holder = {
    type this = struct {
        ep : ep_t
    }
}

instance client : endpoint_m
"""

CALLS_THE_EXACT_NAME = """#lang ivy1.7

include lib

var client : holder

object user = {
    action go = {
        var x := client.ep
    }
}
"""

EXACT = "var x := client.ep"


class TestTheExactNameAfterAParse:
    """A member row that holds the call's own name answers by the word, parsed or not.

    With no receiver, a name a member row holds as written is taken before a state
    variable's sort. A file scope can hold two programs' declarations of one name:
    here the calls' file declares a state variable `client` and the scanned file an
    instance of that name, beside the variable's sort. On the scan no row holds
    `client.ep`, so the walk goes through the variable's sort and asks for that
    sort's file. The row that file's parse gives the exact name is the one that
    answers, as it does when the file was parsed before the request: the answer
    does not depend on which request parsed the file.
    """

    @pytest.mark.parametrize("state", ["scanned", "parsed"])
    def test_the_instances_member_answers_scanned_or_parsed(self, tmp_path, state):
        indexer, main, lib = _workspace(
            tmp_path / "w", EXACT_NAME, CALLS_THE_EXACT_NAME
        )
        if state == "parsed":
            ensure_deep_parsed(indexer, str(lib))
        else:
            assert _rows(indexer, "client.ep") == []
            assert _rows(indexer, "holder.ep") == []
        at = cursor_at(CALLS_THE_EXACT_NAME, EXACT, "ep")
        answer = definition_at(indexer, main, at)
        exact = _one(indexer, "client.ep", lib)
        through_the_sort = _one(indexer, "holder.ep", lib)
        assert exact.range[0] != through_the_sort.range[0]
        assert answer == as_locations([exact])
        assert _hover_at(indexer, main, at) == format_hover_content(exact.symbol)


class TestEveryStepOfTheWalk:
    """Each step that lacks a row parses its own sort's file, in one request."""

    def test_a_field_then_an_instances_member_parse_a_file_each(self, tmp_path):
        parser = _CountingParser()
        indexer, main, lib = _workspace(
            tmp_path / "w",
            DECLARES,
            CALLS_THROUGH_A_STRUCT,
            parser=parser,
            more={"structs.ivy": STRUCTS},
        )
        assert _rows(indexer, "stream_data.append") == []
        assert parser.parsed == []
        at = cursor_at(CALLS_THROUGH_A_STRUCT, CHAIN, "append")
        answer = definition_at(indexer, main, at)
        assert parser.parsed == ["main.ivy", "structs.ivy", "lib.ivy"]
        member = _one(indexer, "stream_data.append", lib)
        assert answer == as_locations([member])
        assert _hover_at(indexer, main, at) == format_hover_content(member.symbol)
        assert parser.parsed == ["main.ivy", "structs.ivy", "lib.ivy"]

    def test_a_field_of_a_sort_ivy_instantiates_still_asks_the_library(self, tmp_path):
        # `tp.items.append`, `items : vector[t]` in a file only scanned: the field's
        # row waits for that file's parse, and the member is the library's, asked
        # for by its full name; the sort's own rows never answer for it.
        parser = _CountingParser()
        indexer, main, _lib = _workspace(
            tmp_path / "w", VECTORS, CALLS_A_VECTOR, parser=parser
        )
        ensure_deep_parsed(indexer, str(main))
        assert parser.parsed == ["main.ivy"]
        declarations = [object()]
        library = _Library(declarations)
        found = method_call_rows(
            indexer,
            str(main),
            cursor_at(CALLS_A_VECTOR, VECTOR, "append"),
            CALLS_A_VECTOR.split("\n"),
            FileScope.of(indexer, str(main)),
            library,
        )
        assert parser.parsed == ["main.ivy", "lib.ivy"]
        assert library.asked == ["vector[t].append"]
        assert found.rows is declarations
        assert found.library and found.missing is None


class TestTheFileScopeNamesTheFile:
    """Only a file of the calls' file scope is parsed for a sort; only it answers."""

    def test_a_namesake_outside_the_file_scope_is_never_parsed(self, tmp_path):
        # The calls' file includes nothing; `elsewhere.ivy` declares the sorts it
        # names and reads its modules itself, so its parse would give the members.
        parser = _CountingParser()
        indexer, main, _lib = _workspace(
            tmp_path / "w",
            "#lang ivy1.7\n",
            CALLS_ALONE,
            parser=parser,
            more={"elsewhere.ivy": DECLARES},
        )
        elsewhere = main.parent / "elsewhere.ivy"
        assert len(_rows(indexer, "stream_data", elsewhere)) == 1
        at = cursor_at(CALLS_ALONE, FORMAL, "append")
        answer = definition_at(indexer, main, at)
        value = _hover_at(indexer, main, at)
        assert "main.ivy" in parser.parsed
        assert "elsewhere.ivy" not in parser.parsed
        assert _rows(indexer, "stream_data.append") == []
        assert answer == as_locations(word_rows(indexer, main, at))
        assert _no_declaration("append") not in value


class TestOneParsePerFile:
    """A sort's file is parsed once, and a request waits for it."""

    def test_later_requests_do_not_parse_the_sorts_file_again(self, tmp_path):
        parser = _CountingParser()
        indexer, main, _lib = _workspace(tmp_path / "w", DECLARES, parser=parser)
        assert parser.parsed.count("lib.ivy") == 0
        at = cursor_at(CALLS, FORMAL, "append")
        definition_at(indexer, main, at)
        assert parser.parsed.count("lib.ivy") == 1
        _hover_at(indexer, main, at)
        definition_at(indexer, main, cursor_at(CALLS, FIELD, "poke"))
        assert parser.parsed.count("lib.ivy") == 1

    def test_a_file_that_gave_no_member_is_not_parsed_again(self, tmp_path):
        parser = _CountingParser()
        indexer, main, _lib = _workspace(
            tmp_path / "w", LEANS, CALLS_WITH_MODULES, parser=parser
        )
        at = cursor_at(CALLS_WITH_MODULES, FORMAL, "append")
        definition_at(indexer, main, at)
        assert parser.parsed.count("lib.ivy") == 1
        _hover_at(indexer, main, at)
        assert parser.parsed.count("lib.ivy") == 1

    def test_a_request_asks_for_a_file_once_and_ends(self, tmp_path):
        # The walk stops on the same sort after its file's parse: the file is not
        # asked for again, and the request ends.
        indexer, main, lib = _workspace(tmp_path / "w", LEANS, CALLS_WITH_MODULES)
        recorder = _AskedIndexer(indexer)
        at = cursor_at(CALLS_WITH_MODULES, FORMAL, "append")
        answers: list = []
        request = threading.Thread(
            target=lambda: answers.append(definition_at(recorder, main, at)),
            daemon=True,
        )
        request.start()
        request.join(10)
        assert not request.is_alive(), "the walk does not end"
        assert recorder.asked == ["lib.ivy"]
        assert answers == [as_locations([_one(indexer, "stream_data", lib)])]

    def test_two_requests_at_once_parse_a_file_once(self, tmp_path):
        parser = _CountingParser(hold="lib.ivy")
        indexer, _main, lib = _workspace(tmp_path / "w", DECLARES, parser=parser)
        parsed: List[bool] = []
        started = threading.Event()

        def request() -> None:
            started.set()
            parsed.append(indexer.parse_for_navigation(str(lib)))

        first = threading.Thread(target=request)
        second = threading.Thread(target=request)
        first.start()
        assert parser.entered.wait(10)
        started.clear()
        second.start()
        assert started.wait(10)
        # The second request either waits for the first one's parse, or starts its
        # own: half a second is enough for it to have entered the parser.
        parser.entered_again.wait(0.5)
        parser.release.set()
        first.join(20)
        second.join(20)
        assert parser.parsed.count("lib.ivy") == 1
        assert sorted(parsed) == [False, True]
        assert len(_kept(indexer, "stream_data.append", lib)) == 1

    def test_a_parse_of_one_file_does_not_hold_requests_for_another(self, tmp_path):
        # While one file's parse for the walk runs, a file the index has parsed
        # answers at once, and a request for another file is not held by the first
        # file's lock: it goes on to the parser, whose own lock is the only wait
        # the two can share.
        parser = _CountingParser(hold="lib.ivy")
        indexer, main, lib = _workspace(tmp_path / "w", DECLARES, parser=parser)
        mod = main.parent / "mod.ivy"
        assert indexer.deep_parse_on_demand(str(main)) is True
        first = threading.Thread(target=indexer.parse_for_navigation, args=(str(lib),))
        first.start()
        assert parser.entered.wait(10)
        answers: List[bool] = []

        def others() -> None:
            answers.append(indexer.parse_for_navigation(str(main)))
            answers.append(indexer.parse_for_navigation(str(mod)))

        other = threading.Thread(target=others, daemon=True)
        other.start()
        # Well under the time the held parse waits for its release.
        other.join(3)
        held = other.is_alive()
        parser.release.set()
        first.join(20)
        other.join(20)
        assert not held, "a request for another file waited for the parse"
        assert answers == [False, True]

    def test_a_request_that_waited_for_anothers_parse_reads_its_rows(self, tmp_path):
        # Two requests at one call. The second walks the scan's rows while the
        # first is inside the declaring file's parse, waits for that parse, and
        # then answers from the rows it gave. The call steps through a struct's
        # field, so the member's line is not its sort's: rows read before the
        # parse would answer the struct's own row.
        parser = _CountingParser(hold="lib.ivy")
        indexer, main, lib = _workspace(tmp_path / "w", DECLARES, parser=parser)
        late = _AskedIndexer(indexer, watch="lib.ivy")
        at = cursor_at(CALLS, FIELD, "poke")
        answers: Dict[str, object] = {}

        def ask(name: str, through) -> None:
            answers[name] = definition_at(through, main, at)

        first = threading.Thread(target=ask, args=("first", indexer))
        second = threading.Thread(target=ask, args=("second", late))
        first.start()
        assert parser.entered.wait(10)
        second.start()
        assert late.watched.wait(10)
        parser.entered_again.wait(0.5)
        parser.release.set()
        first.join(20)
        second.join(20)
        member = as_locations([_one(indexer, "leaf.poke", lib)])
        assert member != as_locations([_one(indexer, "holder", lib)])
        assert answers == {"first": member, "second": member}
        assert parser.parsed.count("lib.ivy") == 1

    def test_a_parse_the_parsers_lock_refused_is_tried_again(self, tmp_path):
        # The request whose parse was refused has no answer; the file stays
        # unparsed and unmarked, and the next request parses it.
        parser = _CountingParser(refuse="lib.ivy")
        indexer, main, lib = _workspace(tmp_path / "w", DECLARES, parser=parser)
        at = cursor_at(CALLS, FORMAL, "append")
        with pytest.raises(TimeoutError):
            definition_at(indexer, main, at)
        assert _kept_rows(indexer, lib) is None
        answer = definition_at(indexer, main, at)
        assert answer == as_locations([_one(indexer, "stream_data.append", lib)])
        assert parser.parsed.count("lib.ivy") == 2

    def test_each_parse_is_logged_with_its_duration(self, tmp_path, caplog):
        indexer, main, _lib = _workspace(tmp_path / "w", DECLARES)
        with caplog.at_level(logging.INFO, logger=_INDEXER_LOGGER):
            definition_at(indexer, main, cursor_at(CALLS, FORMAL, "append"))
        parsed = re.compile(
            r"On-demand deep parse: (\S+) \(\d+\.\d\d s, rows kept for navigation\)"
        )
        names = [m.group(1) for m in map(parsed.fullmatch, caplog.messages) if m]
        assert names == ["lib.ivy"]


def _index_reading(indexer, saved: Path, of: Path) -> tuple:
    """What the index's other readers read once *saved* is saved.

    A save wires the requirement graph from the index's rows. Returns the graph's
    actions, state variables and edges, the rows the index holds for file *of*,
    and the number of symbols the workspace search reads. A monitor's row is named
    with a number that differs from one parse of its file to the next
    (``short[before6]``): it is written here without the number.
    """
    indexer.reindex_file_with_dependents(
        str(saved), indexer.next_reindex_generation(str(saved))
    )
    graph = indexer.requirement_graph.snapshot()
    numbered = re.compile(r"\[(before|after|implement|around)\d+\]")
    return (
        sorted((a.file, a.line, a.qualified_name) for a in graph.actions.values()),
        sorted({numbered.sub(r"[\1]", str(key)) for key in graph.state_vars}),
        sorted((str(s), str(kind), str(t)) for s, kind, t in graph.edges),
        [
            (row.name, row.decl_keyword, row.range)
            for row in indexer.get_symbols(str(of))
        ],
        len(indexer.lookup_all_symbols()),
    )


# The calls' file monitors an action that a file continuing the object declares, two
# continuations deep. The lexer scan nests that action's row; Ivy's parser names it
# whole, at the top of its file. The requirement graph names both alike, so it places
# the action on its declaration while the index holds either; the index's own rows
# tell the two apart.
MONITORS_REOPENED = (
    CALLS_REOPENED
    + """
before packet.quic_packet.short(pkt:packet.quic_packet, y:byte) {
    require y = y
}
"""
)


class TestTheIndexKeepsItsRows:
    """A parse for the walk changes nothing another reader of the index reads."""

    def test_a_save_after_the_request_reads_what_one_before_it_read(self, tmp_path):
        indexer, main, reopens, again = _reopened(
            tmp_path / "w", more={"main.ivy": MONITORS_REOPENED}
        )
        before = _index_reading(indexer, main, again)
        at = cursor_at(MONITORS_REOPENED, PTYPE, "ptype")
        answer = definition_at(indexer, main, at)
        _hover_at(indexer, main, at)
        # The request did parse both files that continue the object, for the walk.
        assert _kept_rows(indexer, again) is not None
        assert answer == as_locations([_continued_objects(indexer, "ptype", reopens)])
        assert _index_reading(indexer, main, again) == before

    def test_a_parse_by_the_index_does_change_that_reading(self, tmp_path):
        # The control: once the index itself parses the file, its rows of the file are
        # the parse's. The graph has the monitored action on its declaration throughout.
        indexer, main, _reopens, again = _reopened(
            tmp_path / "w", more={"main.ivy": MONITORS_REOPENED}
        )
        before = _index_reading(indexer, main, again)
        short = [each for each in before[0] if each[2] == "packet.quic_packet.short"]
        assert [Path(each[0]) for each in short] == [again]
        ensure_deep_parsed(indexer, str(again))
        after = _index_reading(indexer, main, again)
        short = [each for each in after[0] if each[2] == "packet.quic_packet.short"]
        assert [Path(each[0]) for each in short] == [again]
        assert after[3] != before[3]


class _OneParse:
    """A parser object that has `parse` and nothing else."""

    def __init__(self) -> None:
        self.wrapped = IvyParserWrapper()
        self.parsed: List[str] = []

    def parse(self, source: str, filename: str):
        self.parsed.append(Path(filename).name)
        return self.wrapped.parse(source, filename)


class TestAParserWithOneParse:
    """A parser that offers no parse leaving Ivy's labels apart is asked its one."""

    def test_the_sorts_file_is_parsed_by_it_and_its_rows_kept(self, tmp_path):
        parser = _OneParse()
        indexer, main, lib = _workspace(tmp_path / "w", DECLARES, parser=parser)
        at = cursor_at(CALLS, FORMAL, "append")
        value = _hover_at(indexer, main, at)
        assert parser.parsed.count("lib.ivy") == 1
        member = _one(indexer, "stream_data.append", lib)
        assert _kept_rows(indexer, lib) is not None
        assert value == format_hover_content(member.symbol)


class TestIvysLabelCounter:
    """A parse for the walk leaves the numbering of the index's later parses as it was.

    Ivy numbers each monitor's body from one counter for the whole process, and
    the index's rows carry those numbers (``short[before6]``). A parse for the
    walk joins no index, so it puts the counter back.
    """

    def test_a_parse_for_the_walk_leaves_the_counter_where_it_was(self, tmp_path):
        import ivy.ivy_parser as ivy_parser

        indexer, main, _reopens, _again = _reopened(
            tmp_path / "w", more={"main.ivy": MONITORS_REOPENED}
        )
        before = ivy_parser.label_counter
        assert indexer.parse_for_navigation(str(main)) is True
        # The file's monitor was numbered, in the rows kept for the walk.
        numbered = [
            name
            for name, _row in iter_qualified_rows(_kept_rows(indexer, main))
            if re.search(r"\[before\d+\]", name)
        ]
        assert numbered
        assert ivy_parser.label_counter == before
        # The control: the index's own parse of the same file moves the counter.
        assert indexer.deep_parse_on_demand(str(main)) is True
        assert ivy_parser.label_counter > before

    def test_a_rejected_file_leaves_the_counter_where_it_was(self, tmp_path):
        import ivy.ivy_parser as ivy_parser

        # A monitor, then a line Ivy rejects.
        rejected = MONITORS_REOPENED + "\nobject broken = {\n    action\n"
        parser = _CountingParser()
        indexer, main, _reopens, _again = _reopened(
            tmp_path / "w", parser=parser, more={"main.ivy": rejected}
        )
        before = ivy_parser.label_counter
        assert indexer.parse_for_navigation(str(main)) is False
        # The file was parsed, and rejected.
        assert parser.parsed.count("main.ivy") == 1
        assert _kept_rows(indexer, main) is None
        assert ivy_parser.label_counter == before
        # The control: the index's own parse of the same file is rejected too,
        # and moves the counter.
        assert indexer.deep_parse_on_demand(str(main)) is False
        assert parser.parsed.count("main.ivy") == 2
        assert ivy_parser.label_counter > before


class TestWhenTheIndexParsesTheFileItself:
    """Rows kept for the walk give way once the index holds the file's own parse."""

    def test_a_file_opened_after_the_request_is_read_by_the_index(self, tmp_path):
        parser = _CountingParser()
        indexer, main, lib = _workspace(tmp_path / "w", DECLARES, parser=parser)
        at = cursor_at(CALLS, FORMAL, "append")
        first = definition_at(indexer, main, at)
        assert _kept_rows(indexer, lib) is not None
        # Opening the file parses it for the index, once more.
        ensure_deep_parsed(indexer, str(lib))
        assert _kept_rows(indexer, lib) is None
        assert len(_rows(indexer, "stream_data.append", lib)) == 1
        assert definition_at(indexer, main, at) == first
        assert parser.parsed.count("lib.ivy") == 2

    def test_a_file_the_index_parsed_is_not_parsed_for_the_walk(self, tmp_path):
        parser = _CountingParser()
        indexer, main, lib = _workspace(tmp_path / "w", DECLARES, parser=parser)
        ensure_deep_parsed(indexer, str(lib))
        recorder = _AskedIndexer(indexer)
        answer = definition_at(recorder, main, cursor_at(CALLS, FORMAL, "append"))
        assert recorder.asked == []
        assert indexer.parse_for_navigation(str(lib)) is False
        assert _kept_rows(indexer, lib) is None
        assert answer == as_locations([_one(indexer, "stream_data.append", lib)])
        assert parser.parsed.count("lib.ivy") == 1

    def test_a_file_the_index_failed_to_parse_is_not_parsed_for_the_walk(
        self, tmp_path
    ):
        # The index tried the file and Ivy's parser rejected it: its scan's rows
        # stand, and a parse for the walk would fail the same way.
        parser = _CountingParser()
        indexer, _main, lib = _workspace(tmp_path / "w", REJECTED, parser=parser)
        assert indexer.deep_parse_on_demand(str(lib)) is False
        assert parser.parsed.count("lib.ivy") == 1
        assert indexer.parse_for_navigation(str(lib)) is False
        assert parser.parsed.count("lib.ivy") == 1

    def test_a_file_saved_after_the_request_is_read_anew(self, tmp_path):
        parser = _CountingParser()
        indexer, main, lib = _workspace(tmp_path / "w", DECLARES, parser=parser)
        at = cursor_at(CALLS, FORMAL, "append")
        first = definition_at(indexer, main, at)
        assert _kept_rows(indexer, lib) is not None
        # The declaring file gains two lines above its declarations and is saved.
        lib.write_text(DECLARES.replace("\n", "\n\n# moved\n", 1))
        indexer.reindex_file_with_dependents(
            str(lib), indexer.next_reindex_generation(str(lib))
        )
        assert _kept_rows(indexer, lib) is None
        saved = parser.parsed.count("lib.ivy")
        second = definition_at(indexer, main, at)
        assert second.uri == first.uri
        assert second.range.start.line == first.range.start.line + 2
        # The index holds the save's parse of the file: asked for the walk, the
        # file is not parsed again.
        assert indexer.parse_for_navigation(str(lib)) is False
        assert parser.parsed.count("lib.ivy") == saved

    def test_indexing_the_workspace_again_forgets_the_rows(self, tmp_path):
        parser = _CountingParser()
        indexer, main, lib = _workspace(tmp_path / "w", DECLARES, parser=parser)
        at = cursor_at(CALLS, FORMAL, "append")
        first = definition_at(indexer, main, at)
        assert _kept_rows(indexer, lib) is not None
        indexer.index_workspace()
        assert _kept_rows(indexer, lib) is None
        assert definition_at(indexer, main, at) == first
        assert parser.parsed.count("lib.ivy") == 2

    def test_a_save_during_the_parse_keeps_nothing(self, tmp_path):
        # The file is saved while its parse for the walk runs: that parse read
        # a text the index has replaced, and its rows are not kept.
        parser = _CountingParser(hold="lib.ivy", hold_again=False)
        indexer, _main, lib = _workspace(tmp_path / "w", DECLARES, parser=parser)
        kept: List[bool] = []
        walk = threading.Thread(
            target=lambda: kept.append(indexer.parse_for_navigation(str(lib)))
        )
        walk.start()
        assert parser.entered.wait(10)
        indexer.reindex_file_with_dependents(
            str(lib), indexer.next_reindex_generation(str(lib))
        )
        parser.release.set()
        walk.join(20)
        assert kept == [False]
        assert _kept_rows(indexer, lib) is None
        # The save's own parse gave the index the member's row.
        assert len(_rows(indexer, "stream_data.append", lib)) == 1
