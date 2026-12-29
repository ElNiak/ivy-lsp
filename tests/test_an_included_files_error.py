"""A fault in an included file, shown on the document that includes it.

The open document reads its includes, so an included file that Ivy's parser
rejects gives the document one error. It names the included file and the line
there, stands on the document's own ``include`` line and points at the real
error, whose words it does not repeat. The real error is published on the
included file, unless that file is open and has a list of its own.
"""

from __future__ import annotations

import contextlib
import logging
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from lsprotocol import types as lsp

from ivy_lsp.core.diagnostics.rich_diagnostic import IvyDiagnostic, RelatedLocation
from ivy_lsp.core.indexer.include_resolver import IncludeResolver
from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer
from ivy_lsp.core.parsing.parser_session import IvyParserWrapper
from ivy_lsp.infra.utils import uri_to_path
from ivy_lsp.lsp.diagnostics.compute import compute_diagnostics
from ivy_lsp.lsp.diagnostics.included_files import publish_included_errors, spelled_like
from tests.helpers.include_editor import IncludeEditor
from tests.helpers.pull_diagnostics import diagnostics_server
from tests.helpers.two_protocols import server_resolver, write_ivy_files

pytestmark = pytest.mark.unit

#: For each kind of fault: the text, what the parser says of it and on which line
#: of its own file that stands.
FAULTS = {
    "syntax-error": (
        "#lang ivy1.7\nrelation r\nrelation = q\n",
        "syntax error (unexpected token '=')",
        3,
    ),
    "missing-include": (
        "#lang ivy1.7\n\n\n\n\ninclude nope\n",
        "module nope.ivy not found",
        6,
    ),
    "unclosed-block": (
        "#lang ivy1.7\nobject a = {\n    relation q\n",
        "unexpected end of input",
        3,
    ),
    "back-quote": (
        "#lang ivy1.7\n<<<\n`foo\n>>>\n",
        "unterminated back-quote",
        2,
    ),
}
INCLUDES_LOW = "#lang ivy1.7\ninclude low\n"
FINE = "#lang ivy1.7\n"
BROKEN, SAID, OWN_LINE = FAULTS["syntax-error"]
each_fault = pytest.mark.parametrize(
    "fault, said, own_line", FAULTS.values(), ids=FAULTS.keys()
)


def _named(line: int, name: str = "low.ivy") -> str:
    """What the document's error says of an included file's error on *line*."""
    return f"The included file {name} has an error on line {line}."


def _parsed(folder: Path, text: str, name: str = "m.ivy") -> list[lsp.Diagnostic]:
    """The parser's errors on *text*, as the file *name* in *folder*."""
    resolver = IncludeResolver(str(folder))
    diagnostics = compute_diagnostics(
        IvyParserWrapper(resolver.resolve),
        text,
        str(folder / name),
        SimpleNamespace(resolver=resolver, requirement_graph=None),
    )
    return [
        d
        for d in diagnostics
        if d.source == "ivy" and d.severity == lsp.DiagnosticSeverity.Error
    ]


def _shown(folder: Path, text: str, name: str = "m.ivy") -> list[tuple[int, str]]:
    """The line, from 1, and the message of each error on *text* in *folder*."""
    return [(d.range.start.line + 1, d.message) for d in _parsed(folder, text, name)]


def _shown_with_an_index(
    path: Path, resolver: IncludeResolver, workspace: Path
) -> list[tuple[int, str]]:
    """The same for the file at *path*, after a real index has read *workspace*."""
    parser = IvyParserWrapper(resolver.resolve)
    indexer = WorkspaceIndexer(str(workspace), parser, resolver)
    indexer.index_workspace()
    return [
        (d.range.start.line + 1, d.message)
        for d in compute_diagnostics(parser, path.read_text(), str(path), indexer)
        if d.source == "ivy"
    ]


def _pointed_at(diagnostic: lsp.Diagnostic) -> list[tuple[str, int, str]]:
    """Each place *diagnostic* points at: its file, its line, from 1, and the words."""
    return [
        (uri_to_path(i.location.uri), i.location.range.start.line + 1, i.message)
        for i in diagnostic.related_information or ()
    ]


@each_fault
def test_it_names_the_file_on_its_include_line(fault, said, own_line, tmp_path):
    (tmp_path / "low.ivy").write_text(fault)
    (tmp_path / "fine.ivy").write_text("#lang ivy1.7\n")
    text = "#lang ivy1.7\n# include low\ninclude fine\n  include low\ntype t\n"
    assert _shown(tmp_path, text) == [(4, _named(own_line))]


@each_fault
def test_it_points_at_the_real_error(fault, said, own_line, tmp_path):
    """The folder's name needs quoting in the address of the file."""
    folder = tmp_path / "a #1 folder 100%25"
    folder.mkdir()
    (folder / "low.ivy").write_text(fault)
    (error,) = _parsed(folder, "#lang ivy1.7\ninclude low\n")
    low = os.path.realpath(folder / "low.ivy")
    assert _pointed_at(error) == [(low, own_line, said)]


@pytest.mark.parametrize(
    "link, target",
    [("ws", "there"), ("ws/part", "elsewhere/part"), ("ws/part", "elsewhere/other")],
    ids=["workspace", "folder-of-one-name", "folder-of-another-name"],
)
def test_it_points_below_the_link_that_the_document_is_opened_through(
    link, target, tmp_path
):
    """The client knows the included file by that address, not by its real path."""
    target, link = tmp_path / target, tmp_path / link
    for folder in (target, link.parent):
        folder.mkdir(parents=True, exist_ok=True)
    link.symlink_to(target)
    (target / "low.ivy").write_text(BROKEN)
    (error,) = _parsed(link, INCLUDES_LOW)
    (place,) = error.related_information
    assert place.location.uri == (link / "low.ivy").as_uri()


def test_a_file_that_the_link_does_not_lead_to_keeps_its_real_path(tmp_path):
    """The document's folder is a link, and the file stands beside its target."""
    part, beside = tmp_path / "there" / "part", tmp_path / "there" / "low.ivy"
    part.mkdir(parents=True)
    beside.write_text(BROKEN)
    link = tmp_path / "ws" / "part"
    link.parent.mkdir()
    link.symlink_to(part)
    document = str(link / "m.ivy")
    assert spelled_like(str(beside), document) == str(beside)
    (part / "low.ivy").write_text(BROKEN)
    assert spelled_like(str(part / "low.ivy"), document) == str(link / "low.ivy")


def test_a_file_with_two_errors_gives_the_document_one(tmp_path):
    (tmp_path / "low.ivy").write_text("#lang ivy1.7\n<<<\n`foo\n>>>\n<<<\n`bar\n>>>\n")
    (error,) = _parsed(tmp_path, "#lang ivy1.7\ninclude low\n")
    assert error.message == _named(2)
    said = "unterminated back-quote"
    assert [place[1:] for place in _pointed_at(error)] == [(2, said), (5, said)]


@pytest.mark.parametrize(
    "above",
    [["<<<", "include low", ">>>"], ["include lo"]],
    ids=["native-block", "shorter-name"],
)
def test_it_stands_on_the_first_include_of_that_file(above, tmp_path):
    """Text of a native block is no include, and a longer name is another file's."""
    text, _said, own_line = FAULTS["missing-include"]
    (tmp_path / "low.ivy").write_text(text)
    (tmp_path / "lo.ivy").write_text("#lang ivy1.7\n")
    lines = ["#lang ivy1.7", *above, "include low", "type t", "include low"]
    shown = _shown(tmp_path, "\n".join(lines) + "\n")
    assert shown == [(len(above) + 2, _named(own_line))]


@each_fault
def test_a_fault_two_includes_away_is_shown_on_a_line_the_document_has(
    fault, said, own_line, tmp_path
):
    (tmp_path / "low.ivy").write_text(fault)
    (tmp_path / "mid.ivy").write_text("#lang ivy1.7\ninclude low\n")
    ((line, message),) = _shown(tmp_path, "#lang ivy1.7\ninclude mid\n")
    assert message == _named(own_line)
    assert 1 <= line <= 2


@each_fault
def test_the_documents_own_fault_names_no_file(fault, said, own_line, tmp_path):
    """A missing include is left to the structural check, which names it."""
    own = [] if said == "module nope.ivy not found" else [(own_line, said)]
    assert _shown(tmp_path, fault, "low.ivy") == own


@each_fault
def test_a_fault_two_includes_away_stands_on_the_include_that_reaches_it(
    fault, said, own_line, tmp_path
):
    """The index is a real one: a file with a fault keeps its include edges."""
    (tmp_path / "low.ivy").write_text(fault)
    (tmp_path / "mid.ivy").write_text("#lang ivy1.7\ninclude low\n")
    (tmp_path / "fine.ivy").write_text("#lang ivy1.7\n")
    text = "#lang ivy1.7\ntype t\ninclude fine\ninclude mid\n"
    (tmp_path / "m.ivy").write_text(text)
    shown = _shown_with_an_index(
        tmp_path / "m.ivy", IncludeResolver(str(tmp_path)), tmp_path
    )
    assert shown == [(4, _named(own_line))]


def test_a_fault_reached_through_three_files_stands_on_the_first_ones_include(
    tmp_path,
):
    (tmp_path / "low.ivy").write_text(BROKEN)
    includes = {"third": "low", "second": "third", "first": "second"}
    for name, included in includes.items():
        (tmp_path / f"{name}.ivy").write_text(f"#lang ivy1.7\ninclude {included}\n")
    (tmp_path / "fine.ivy").write_text("#lang ivy1.7\n")
    document = tmp_path / "m.ivy"
    document.write_text("#lang ivy1.7\ntype t\ninclude fine\ninclude first\n")
    shown = _shown_with_an_index(document, IncludeResolver(str(tmp_path)), tmp_path)
    assert shown == [(4, _named(OWN_LINE))]


@pytest.mark.parametrize(
    "broken, includes",
    [("q", ["q_lib", "common"]), ("p/p_stack", ["common", "q_lib"])],
    ids=["the-other-folders", "the-documents-own"],
)
def test_of_two_files_with_one_name_the_include_that_read_the_broken_one_is_marked(
    broken, includes, tmp_path
):
    """Ivy reads a name once, so the first include that leads to it reads its file.

    Protocol Q's ``q_lib`` includes ``common``, which is Q's file there; the
    document, in P's folder, has a ``common`` beside it.
    """
    bodies = {"q": "type u\n", "p/p_stack": "type u\n"}
    bodies[broken] = "relation r\nrelation = q\n"
    lines = ["type t", *(f"include {name}" for name in includes)]
    write_ivy_files(
        tmp_path,
        {
            **{f"protocol-testing/{at}/common.ivy": b for at, b in bodies.items()},
            "protocol-testing/q/q_lib.ivy": "include common\n",
            "protocol-testing/p/p_stack/m.ivy": "\n".join(lines) + "\n",
        },
    )
    shown = _shown_with_an_index(
        tmp_path / "protocol-testing/p/p_stack/m.ivy",
        server_resolver(tmp_path),
        tmp_path,
    )
    assert shown == [(3, _named(OWN_LINE, "common.ivy"))]


def test_a_document_opened_through_a_link_is_not_an_included_file(tmp_path):
    """The parse knows the document by another path than the editor's."""
    text = FAULTS["missing-include"][0]
    (tmp_path / "real.ivy").write_text(text)
    (tmp_path / "link.ivy").symlink_to(tmp_path / "real.ivy")
    result = IvyParserWrapper().parse(text, os.path.realpath(tmp_path / "link.ivy"))
    (error,) = compute_diagnostics(
        None, text, str(tmp_path / "link.ivy"), parse_result=result
    )
    assert (error.range.start.line, error.message) == (5, "module nope.ivy not found")


@pytest.mark.parametrize("above", [0, 5000], ids=["short-file", "long-file"])
@pytest.mark.parametrize("through", ["low", "mid"], ids=["direct", "two-away"])
@pytest.mark.parametrize("indexed_so", [True, False], ids=["from-the-start", "since"])
def test_a_file_that_is_not_utf_8_is_named_with_the_line(
    indexed_so, through, above, tmp_path
):
    """Whether the index was built before the file was written so, or after."""
    low, mid = tmp_path / "low.ivy", tmp_path / "mid.ivy"
    lines = ["#lang ivy1.7", *["type t%d" % n for n in range(above)], "# caf\xe9", ""]
    mid.write_text("#lang ivy1.7\ninclude low\n")
    low.write_text("#lang ivy1.7\n")
    if indexed_so:
        low.write_bytes("\n".join(lines).encode("latin-1"))
    resolver = IncludeResolver(str(tmp_path))
    indexer = WorkspaceIndexer(
        str(tmp_path), IvyParserWrapper(resolver.resolve), resolver
    )
    indexer.index_workspace()
    low.write_bytes("\n".join(lines).encode("latin-1"))
    text = f"#lang ivy1.7\ntype t\ninclude {through}\n"
    (error,) = [
        d
        for d in compute_diagnostics(
            IvyParserWrapper(resolver.resolve), text, str(tmp_path / "m.ivy"), indexer
        )
        if d.source == "ivy"
    ]
    assert (error.range.start.line + 1, error.message) == (3, _named(above + 2))
    said = "the file is not UTF-8 text (byte 0xe9)"
    assert _pointed_at(error) == [(os.path.realpath(low), above + 2, said)]


# --- the real error, on its own file ---


@pytest.fixture
def start_editor(tmp_path):
    """Start an editor on ``tmp_path``, once the test has written its files."""
    with contextlib.ExitStack() as made:
        yield lambda: made.enter_context(IncludeEditor(tmp_path.resolve()))


@pytest.mark.asyncio
@each_fault
async def test_the_real_error_is_published_on_its_file(
    fault, said, own_line, tmp_path, start_editor
):
    """On the line, and but for a missing include in the words, that it shows open."""
    (tmp_path / "low.ivy").write_text(fault)
    editor = start_editor()
    await editor.open("m.ivy", INCLUDES_LOW)
    assert editor.lists("m.ivy") == [[(2, _named(own_line))]]
    assert editor.lists("low.ivy") == [[(own_line, said)]]

    await editor.open("low.ivy", fault)
    if said == "module nope.ivy not found":
        said = "Unresolved include: nope"
    assert (own_line, said) in editor.lists("low.ivy")[-1]


@pytest.mark.asyncio
@pytest.mark.parametrize("event", ["save", "change", "close"])
async def test_it_goes_when_the_document_reports_it_no_more(
    event, tmp_path, start_editor
):
    low = tmp_path / "low.ivy"
    low.write_text(BROKEN)
    editor = start_editor()
    await editor.open("m.ivy", INCLUDES_LOW)
    if event == "save":
        low.write_text(FINE)
        await editor.save("m.ivy")
    elif event == "change":
        await editor.edit("m.ivy", FINE)
    else:
        await editor.close("m.ivy")
    assert editor.lists("low.ivy") == [[(OWN_LINE, SAID)], []]


@pytest.mark.asyncio
async def test_it_stays_while_another_open_document_reports_it(tmp_path, start_editor):
    (tmp_path / "low.ivy").write_text(BROKEN)
    editor = start_editor()
    await editor.open("m.ivy", INCLUDES_LOW)
    await editor.open("n.ivy", INCLUDES_LOW)
    await editor.close("m.ivy")
    assert editor.lists("low.ivy")[-1] == [(OWN_LINE, SAID)]
    await editor.close("n.ivy")
    assert editor.lists("low.ivy")[-1] == []


@pytest.mark.asyncio
async def test_an_edit_elsewhere_in_the_document_publishes_it_once(
    tmp_path, start_editor
):
    """The immediate list of an edit holds no parser error, and clears nothing."""
    (tmp_path / "low.ivy").write_text(BROKEN)
    editor = start_editor()
    await editor.open("m.ivy", INCLUDES_LOW)
    await editor.edit("m.ivy", INCLUDES_LOW + "type t\n")
    assert editor.lists("low.ivy") == [[(OWN_LINE, SAID)]]


@pytest.mark.asyncio
async def test_an_open_files_own_list_is_left_alone(tmp_path, start_editor):
    """It holds an unsaved fix. When it closes, the file on disk is the broken one."""
    (tmp_path / "low.ivy").write_text(BROKEN)
    editor = start_editor()
    await editor.open("low.ivy", FINE)
    await editor.open("m.ivy", INCLUDES_LOW)
    assert editor.lists("m.ivy") == [[(2, _named(OWN_LINE))]]
    assert editor.lists("low.ivy") == [[]]
    await editor.close("low.ivy")
    assert editor.lists("low.ivy") == [[], [(OWN_LINE, SAID)]]


@pytest.mark.asyncio
async def test_a_file_opened_through_a_link_is_open(tmp_path, start_editor):
    (tmp_path / "low.ivy").write_text(BROKEN)
    (tmp_path / "link.ivy").symlink_to(tmp_path / "low.ivy")
    editor = start_editor()
    await editor.open("link.ivy", BROKEN)
    await editor.open("m.ivy", INCLUDES_LOW)
    assert editor.lists("low.ivy") == []


@pytest.mark.asyncio
async def test_it_goes_when_the_mended_file_is_saved_and_closed(tmp_path, start_editor):
    """The save has the document that includes it published again."""
    (tmp_path / "low.ivy").write_text(BROKEN)
    (tmp_path / "m.ivy").write_text(INCLUDES_LOW)
    editor = start_editor()
    await editor.open("m.ivy", INCLUDES_LOW)
    await editor.open("low.ivy", BROKEN)
    await editor.edit("low.ivy", FINE)
    await editor.save("low.ivy")
    assert editor.lists("m.ivy")[-1] == []
    await editor.close("low.ivy")
    assert editor.lists("low.ivy")[-1] == []


@pytest.mark.asyncio
async def test_a_document_opened_again_unchanged_reports_it_again(
    tmp_path, start_editor, caplog
):
    """Such an open is answered from the index's own parse."""
    (tmp_path / "low.ivy").write_text(BROKEN)
    (tmp_path / "m.ivy").write_text(INCLUDES_LOW)
    editor = start_editor()
    await editor.open("m.ivy", INCLUDES_LOW)
    await editor.close("m.ivy")
    with caplog.at_level(logging.INFO):
        await editor.open("m.ivy", INCLUDES_LOW)
    assert "Unchanged open" in caplog.text
    assert editor.lists("low.ivy") == [[(OWN_LINE, SAID)], [], [(OWN_LINE, SAID)]]


def test_a_pointer_that_is_no_error_publishes_nothing(tmp_path):
    """A note on an include may point at what the included file holds."""
    server = diagnostics_server()
    uri = (tmp_path / "m.ivy").as_uri()
    server.workspace.text_documents = {uri: SimpleNamespace(uri=uri)}
    note = IvyDiagnostic(
        code="ivy.module.inheritedRequirements",
        message="Brings 1 requirements into scope",
        line=1,
        related=[RelatedLocation(str(tmp_path / "low.ivy"), 2, message="require: x")],
    )
    publish_included_errors(server, uri, [note.to_lsp()])
    server.text_document_publish_diagnostics.assert_not_called()
