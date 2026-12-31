"""The editor shows one mistake once, by the server's own diagnostic.

After a save or a verify a document has two lists: the server's own diagnostics
and Ivy's. Ivy's diagnostic is left out when it reports a mistake that the
server's own list reports already: a syntax error, an unclosed block, a repeated
declaration or a missing include, misspelt or not. Every other Ivy error stays.
When the mistake is fixed, neither diagnostic stays behind.

The server's own lists here are the ones it computes for the text. Each Ivy line
is in the words of Ivy 1.7's checker for a model with that fault. The file is
``m.ivy``, the folder of a missing include is short, and a case may change the
line, the token or the name.
"""

from __future__ import annotations

import asyncio
import threading
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from lsprotocol import types as lsp

from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel
from ivy_lsp.core.diagnostics.modes import MODES
from ivy_lsp.core.indexer.include_resolver import IncludeResolver
from ivy_lsp.core.ivy_run import IvyRunner, ProcessRun, RunWorkspace
from ivy_lsp.core.parsing.parser_session import IvyParserWrapper
from ivy_lsp.infra.utils.ivy_output import parse_ivy_output
from ivy_lsp.lsp import commands_helpers
from ivy_lsp.lsp.diagnostics.compute import (
    compute_diagnostics,
    diagnostics_from_run,
    without_repeats,
)
from ivy_lsp.lsp.diagnostics.publisher import DiagnosticCache
from tests.helpers.lsp_commands import (
    namedtuple_params,
    plain_resolver,
    registered_handlers,
)
from tests.helpers.pull_diagnostics import diagnostics_handlers, diagnostics_server
from tests.helpers.scripted_interpreter import ScriptedInterpreter

pytestmark = pytest.mark.unit

_NOT_FOUND = "not found in current directory or module path"

SYNTAX = "#lang ivy1.7\nrelation r\nrelation = q\n"
SYNTAX_PRINTED = "m.ivy(3): error: token '=': syntax error"
UNCLOSED = "#lang ivy1.7\nrelation r\nobject a = {\n    relation q\n"
UNCLOSED_PRINTED = "m.ivy: error: unexpected end of input"
REPEATED = "#lang ivy1.7\ntype t\nrelation r(X:t)\nrelation r(X:t)\n"
REPEATED_PRINTED = "m.ivy(4): error: redefining r (from m.ivy: line 3)"
MISSING = "#lang ivy1.7\nrelation r\ninclude nope\n"
MISSING_PRINTED = f"m.ivy: line 3: error: module /ivy/include/1.7/nope.ivy {_NOT_FOUND}"
#: ``order`` is a module of Ivy's library.
MISSPELT = MISSING.replace("nope", "ordr")
MISSPELT_PRINTED = MISSING_PRINTED.replace("nope", "ordr")
REPEATED_ENUM = "#lang ivy1.7\ntype t\ntype xy = {x,y}\ntype xy = {x,y}\n"
UNKNOWN_SYMBOL = "error: unknown symbol: undefinedthing"

#: Each text's mistake gone.
FIXED = "#lang ivy1.7\nrelation r\nrelation q\n"

#: One text and what Ivy prints for it, for each kind of mistake.
MISTAKES = {
    "syntax-error": (SYNTAX, SYNTAX_PRINTED),
    "unclosed-block": (UNCLOSED, UNCLOSED_PRINTED),
    "repeated-declaration": (REPEATED, REPEATED_PRINTED),
    "missing-include": (MISSING, MISSING_PRINTED),
    "misspelt-include": (MISSPELT, MISSPELT_PRINTED),
}
each_mistake = pytest.mark.parametrize(
    "text, printed", MISTAKES.values(), ids=MISTAKES.keys()
)


def _own(text: str, folder: Path, parser: bool = True) -> list[lsp.Diagnostic]:
    """The server's own list for *text*, as ``m.ivy`` in *folder*."""
    resolver = IncludeResolver(str(folder))
    return compute_diagnostics(
        IvyParserWrapper(resolver.resolve) if parser else None,
        text,
        str(folder / "m.ivy"),
        SimpleNamespace(resolver=resolver, requirement_graph=None),
    )


def _errors(diagnostics) -> list[lsp.Diagnostic]:
    """The errors among *diagnostics*."""
    return [d for d in diagnostics if d.severity == lsp.DiagnosticSeverity.Error]


def _ivys(*printed: str) -> list[lsp.Diagnostic]:
    """The diagnostics of an Ivy run that printed these lines."""
    entries = parse_ivy_output("\n".join(["starting ivy_check...", *printed]))
    assert len(entries) == len(printed)
    return [d.to_lsp() for d in diagnostics_from_run(entries)]


def _from_ivy(diagnostics) -> list[str]:
    """The messages of Ivy's diagnostics among *diagnostics*."""
    return [d.message for d in diagnostics if d.source == "ivy_check"]


# --- which of Ivy's diagnostics repeats the server's own ---


@pytest.mark.parametrize(
    "text, printed",
    [
        *MISTAKES.values(),
        (
            "#lang ivy1.7\nrelation r\n}\n",
            "m.ivy(3): error: token '}': syntax error",
        ),
        (
            "#lang ivy1.7\n<<<\n`foo\n>>>\n",
            "m.ivy: m.ivy: line 2: error: unterminated back-quote",
        ),
        (
            "#lang ivy1.7\ntype t\nobject o = {\n  relation r\n}\n"
            "relation o.r\nrelation o.r\n",
            "m.ivy(7): error: redefining o.r (from m.ivy: line 4)",
        ),
    ],
    ids=[*MISTAKES, "closing-brace", "back-quote", "dotted-name"],
)
def test_the_servers_own_diagnostic_stays_and_ivys_goes(text, printed, tmp_path):
    own = _own(text, tmp_path)
    assert _errors(own), "the server reports the mistake itself"
    assert without_repeats(own, _ivys(printed)) == []


@pytest.mark.parametrize("written", ["nope", "ordr", "nearr"])
def test_a_missing_include_goes_when_the_server_did_not_parse(written, tmp_path):
    """Its check of the includes reports it too."""
    (tmp_path / "near.ivy").write_text("#lang ivy1.7\n")
    own = _own(MISSING.replace("nope", written), tmp_path, parser=False)
    printed = MISSING_PRINTED.replace("nope", written)
    assert without_repeats(own, _ivys(printed)) == []


def _on_the_include(diagnostics) -> list[tuple]:
    """Each of *diagnostics* on the third line, as ``(code, message, severity)``."""
    return [
        (d.code, d.message, d.severity) for d in diagnostics if d.range.start.line == 2
    ]


def _misspelt(written: str, meant: str) -> tuple[str, str]:
    """The code and the message of an include that has a suggestion."""
    said = f"Cannot resolve include '{written}'. Did you mean '{meant}'?"
    return "ivy.include.nearMiss", said


@pytest.mark.parametrize("mode", MODES.values(), ids=MODES.keys())
@pytest.mark.parametrize("parser", [True, False], ids=["parsed", "not-parsed"])
@pytest.mark.parametrize(
    "written, code, said",
    [
        ("ordr", *_misspelt("ordr", "order")),
        ("nearr", *_misspelt("nearr", "near")),
        ("nope", "ivy.module.unresolvedInclude", "Unresolved include: nope"),
    ],
    ids=["library-module", "project-file", "no-like-name"],
)
def test_every_mode_shows_one_error_for_a_missing_include(
    written, code, said, parser, mode, tmp_path
):
    """The server's own, before Ivy has checked the file and after."""
    (tmp_path / "near.ivy").write_text("#lang ivy1.7\n")
    own = _own(MISSING.replace("nope", written), tmp_path, parser)
    ivys = _ivys(MISSING_PRINTED.replace("nope", written))

    for shown in (own, own + without_repeats(own, ivys)):
        assert _on_the_include(mode.shown(shown)) == [
            (code, said, lsp.DiagnosticSeverity.Error)
        ]


@pytest.mark.parametrize(
    "text, printed",
    [
        (SYNTAX, f"m.ivy: line 3: {UNKNOWN_SYMBOL}"),
        (REPEATED, f"m.ivy: line 4: {UNKNOWN_SYMBOL}"),
        (MISSING, f"m.ivy: line 3: {UNKNOWN_SYMBOL}"),
        (SYNTAX, "m.ivy(3): error: token ':=': syntax error"),
        (REPEATED, "m.ivy(4): error: redefining a.r (from m.ivy: line 3)"),
        (REPEATED_ENUM, "m.ivy(4): error: redefining x (from m.ivy: line 3)"),
        (MISSING, MISSING_PRINTED.replace("nope", "nada")),
        (MISSING, MISSING_PRINTED.replace("nope", "not_nope")),
        (MISSPELT, f"m.ivy: line 3: {UNKNOWN_SYMBOL}"),
        (MISSPELT, MISSPELT_PRINTED.replace("ordr", "ord")),
        (MISSPELT, MISSPELT_PRINTED.replace("ordr", "not_ordr")),
    ],
    ids=[
        "beside-a-syntax-error",
        "beside-a-repeat",
        "beside-a-missing-include",
        "another-token",
        "another-name",
        "a-constructor-that-starts-the-types-name",
        "another-include",
        "a-longer-include-name",
        "beside-a-misspelt-include",
        "another-include-than-the-misspelt",
        "a-longer-name-than-the-misspelt",
    ],
)
def test_another_ivy_error_on_the_same_line_stays(text, printed, tmp_path):
    """The recorded line, moved to the line the server reports an error on."""
    ivys = _ivys(printed)
    own = _own(text, tmp_path)
    assert ivys[0].range.start.line in {d.range.start.line for d in _errors(own)}
    assert without_repeats(own, ivys) == ivys


@pytest.mark.parametrize(
    "text, printed",
    [
        (SYNTAX, "m.ivy(5): error: token '=': syntax error"),
        (
            "#lang ivy1.7\ntype t\nobject o = {\n  relation r\n}\n"
            "relation o.r\nrelation o.r\n",
            "m.ivy(6): error: redefining o.r (from m.ivy: line 4)",
        ),
        (REPEATED, "m.ivy: error: redefining r"),
        (MISSING, MISSING_PRINTED.replace("line 3", "line 5")),
        (MISSPELT, MISSPELT_PRINTED.replace("line 3", "line 5")),
    ],
    ids=[
        "syntax-error",
        "repeat",
        "repeat-with-no-line",
        "missing-include",
        "misspelt-include",
    ],
)
def test_the_same_kind_of_error_on_another_line_stays(text, printed, tmp_path):
    ivys = _ivys(printed)
    assert without_repeats(_own(text, tmp_path), ivys) == ivys


@pytest.mark.parametrize(
    "included, line",
    [(SYNTAX, 3), (UNCLOSED, 4), (MISSING, 3)],
    ids=["syntax-error", "unclosed-block", "missing-include"],
)
def test_an_included_files_error_is_not_the_documents(included, line, tmp_path):
    """The server puts it on the include's line, where Ivy's own may stand too."""
    (tmp_path / "bad.ivy").write_text(included)
    own = _own("#lang ivy1.7\nrelation z\ninclude bad\n", tmp_path)
    shown = f"The included file bad.ivy has an error on line {line}."
    assert [(d.range.start.line, d.message) for d in _errors(own)] == [(2, shown)]
    ivys = _ivys(SYNTAX_PRINTED, UNCLOSED_PRINTED, MISSING_PRINTED)
    assert without_repeats(own, ivys) == ivys


@pytest.mark.parametrize(
    "text, printed",
    [(SYNTAX, SYNTAX_PRINTED), (UNCLOSED, UNCLOSED_PRINTED)],
    ids=["syntax-error", "unclosed-block"],
)
def test_ivys_error_stays_when_the_server_did_not_parse(text, printed, tmp_path):
    """Its other checks see a brace there at most, not the same error."""
    ivys = _ivys(printed)
    assert without_repeats(_own(text, tmp_path, parser=False), ivys) == ivys


@pytest.mark.parametrize(
    "text, printed",
    [
        (
            "#lang ivy1.7\nobject a = {\n    relation r\n    relation r\n}\n",
            "m.ivy(4): error: redefining a.r (from m.ivy: line 3)",
        ),
        (
            "#lang ivy1.7\nmacro z = { r := true }\nmacro z = { r := true }\n",
            "m.ivy: error: redefining z",
        ),
    ],
    ids=["in-an-object", "macro"],
)
def test_a_repeat_the_server_does_not_see_stays(text, printed, tmp_path):
    ivys = _ivys(printed)
    assert without_repeats(_own(text, tmp_path), ivys) == ivys


def test_the_order_and_the_rest_of_ivys_list_are_kept(tmp_path):
    ivys = _ivys(
        f"m.ivy: line 9: {UNKNOWN_SYMBOL}",
        SYNTAX_PRINTED,
        "m.ivy(5): error: token '=': syntax error",
    )
    assert without_repeats(_own(SYNTAX, tmp_path), ivys) == [ivys[0], ivys[2]]


# --- the places that show both lists ---


class _RunDuringWhich(ScriptedInterpreter):
    """An interpreter that awaits ``meanwhile`` before each run ends."""

    def __init__(self, *output: str, meanwhile=None) -> None:
        super().__init__(*output, ok=False)
        self.meanwhile = meanwhile

    async def run(self, argv, **kwargs) -> ProcessRun:
        if self.meanwhile is not None:
            await self.meanwhile()
        return await super().run(argv, **kwargs)


class _Editor:
    """One document open in a mock server: its handlers, parser and cache are real."""

    def __init__(self, monkeypatch, text: str, *printed: str, meanwhile=None) -> None:
        self.uri = "file:///ws/m.ivy"
        self.server = diagnostics_server()
        self.server.parser = IvyParserWrapper()
        self._handlers, _ = diagnostics_handlers(self.server)
        interpreter = _RunDuringWhich(*printed, meanwhile=meanwhile)
        self.server.ivy = IvyRunner(interpreter, lambda: RunWorkspace(None, None))
        monkeypatch.setattr(
            commands_helpers, "resolve_check_target", lambda _server, path, _text: path
        )
        self.doc = self.server.workspace.get_text_document.return_value
        self.doc.source = text
        self.doc.uri = self.uri
        self.server.workspace.text_documents = {self.uri: self.doc}

    async def _send(self, method: str):
        params = MagicMock(previous_result_id=None, previous_result_ids=[])
        params.text_document.uri = self.uri
        return await self._handlers[method](params)

    async def _end_of_background_work(self) -> None:
        while running := asyncio.all_tasks() - {asyncio.current_task()}:
            await asyncio.wait(running)

    async def save(self) -> None:
        """Save, and wait until the check of the save has ended."""
        await self._send(lsp.TEXT_DOCUMENT_DID_SAVE)
        await self._end_of_background_work()

    async def change(self, text: str) -> None:
        """Put *text* in the document, as an edit does."""
        self.doc.source = text
        self.doc.version += 1
        await self._send(lsp.TEXT_DOCUMENT_DID_CHANGE)

    async def settled_change(self, text: str) -> None:
        """Edit, and wait until the edit's own diagnostics are made."""
        await self.change(text)
        await self._end_of_background_work()

    def published_with_ivys(self) -> list[lsp.PublishDiagnosticsParams]:
        """Each publish that holds a diagnostic of Ivy's."""
        calls = self.server.text_document_publish_diagnostics.call_args_list
        return [c.args[0] for c in calls if _from_ivy(c.args[0].diagnostics)]

    def published(self) -> list[lsp.Diagnostic]:
        """The last list that was published."""
        call = self.server.text_document_publish_diagnostics.call_args
        return call.args[0].diagnostics

    async def pulled(self) -> list[lsp.Diagnostic]:
        """What a pull of the document answers."""
        return (await self._send(lsp.TEXT_DOCUMENT_DIAGNOSTIC)).items

    async def pulled_with_the_workspace(self) -> list[lsp.Diagnostic]:
        """What a pull of the workspace answers for the document."""
        (report,) = (await self._send(lsp.WORKSPACE_DIAGNOSTIC)).items
        return report.items

    async def shown_from_ivy(self) -> list[list[str]]:
        """Ivy's messages in the published list and in both pulls."""
        return [
            _from_ivy(self.published()),
            _from_ivy(await self.pulled()),
            _from_ivy(await self.pulled_with_the_workspace()),
        ]


@each_mistake
@pytest.mark.asyncio
async def test_a_save_shows_the_mistake_once(text, printed, monkeypatch):
    other = f"m.ivy: line 2: {UNKNOWN_SYMBOL}"
    editor = _Editor(monkeypatch, text, printed, other)
    await editor.save()
    assert await editor.shown_from_ivy() == [["unknown symbol: undefinedthing"]] * 3
    assert any(d.source in {"ivy", "ivy-lint"} for d in editor.published())


@each_mistake
@pytest.mark.asyncio
async def test_a_save_that_is_checked_again_shows_ivys_list_meanwhile(
    text, printed, monkeypatch
):
    """The text is the one Ivy checked before, and its list is the one a pull gets."""
    other = f"m.ivy: line 2: {UNKNOWN_SYMBOL}"
    shown = []

    async def look():
        shown.append(_from_ivy(editor.published()))

    editor = _Editor(monkeypatch, text, printed, other, meanwhile=look)
    await editor.save()
    await editor.save()
    assert shown == [[], ["unknown symbol: undefinedthing"]]


@pytest.mark.asyncio
async def test_a_save_whose_entry_is_gone_shows_the_mistake_once(monkeypatch):
    async def forget():
        editor.server.diagnostic_cache.invalidate(editor.uri)

    other = f"m.ivy: line 2: {UNKNOWN_SYMBOL}"
    editor = _Editor(monkeypatch, SYNTAX, SYNTAX_PRINTED, other, meanwhile=forget)
    await editor.save()
    assert _from_ivy(editor.published()) == ["unknown symbol: undefinedthing"]


def _verifying(text: str, *printed: str, meanwhile=None):
    """A server that can verify ``m.ivy``, the call that does it, and its document."""
    interpreter = _RunDuringWhich(*printed, meanwhile=meanwhile)
    server, handlers, _ = registered_handlers(interpreter)
    server.parser = IvyParserWrapper()
    server.indexer.resolver = plain_resolver()
    doc = MagicMock(source=text, version=1)
    server.workspace.get_text_document.return_value = doc
    uri = "file:///ws/m.ivy"
    params = namedtuple_params({"textDocument": {"uri": uri}, "workDoneToken": None})
    return server, lambda: handlers["ivy/verify"](params), doc


def _published_by(server) -> list[lsp.Diagnostic]:
    """The last list *server* published."""
    return server.text_document_publish_diagnostics.call_args.args[0].diagnostics


@each_mistake
@pytest.mark.asyncio
async def test_a_verify_shows_the_mistake_once(text, printed):
    server, verify, _doc = _verifying(text, printed, f"m.ivy: line 2: {UNKNOWN_SYMBOL}")
    result = await verify()
    assert _from_ivy(_published_by(server)) == ["unknown symbol: undefinedthing"]
    _rid, stored = server.diagnostic_cache.get_merged("file:///ws/m.ivy")
    assert stored == _published_by(server)
    assert result["diagnosticCount"] == 2, "the count is of what Ivy reported"


@each_mistake
@pytest.mark.asyncio
async def test_a_verify_shows_the_saved_texts_error_beside_an_unsaved_fix(
    text, printed
):
    """Ivy reads the disk, so the server's own list is of another text."""
    server, verify, _doc = _verifying(FIXED, printed)
    await verify()
    assert _from_ivy(_published_by(server)) == [d.message for d in _ivys(printed)]


# --- the mistake is fixed ---


@each_mistake
@pytest.mark.asyncio
async def test_an_edit_that_fixes_it_leaves_neither(text, printed, monkeypatch):
    editor = _Editor(monkeypatch, text, printed)
    await editor.save()
    await editor.settled_change(FIXED)
    for shown in (editor.published(), await editor.pulled()):
        assert _errors(shown) == []


@each_mistake
@pytest.mark.asyncio
async def test_an_edit_while_ivy_checks_leaves_neither(text, printed, monkeypatch):
    """The check ends with an error of a text that is no longer there."""

    async def fix():
        await editor.change(FIXED)

    editor = _Editor(monkeypatch, text, printed, meanwhile=fix)
    await editor.save()
    for shown in (editor.published(), await editor.pulled()):
        assert _errors(shown) == []


@pytest.mark.asyncio
async def test_an_edit_undone_while_ivy_checks_keeps_ivys_error(monkeypatch):
    async def edit_and_undo():
        await editor.change(FIXED)
        await editor.change("#lang ivy1.7\nrelation r\n")

    editor = _Editor(
        monkeypatch,
        "#lang ivy1.7\nrelation r\n",
        f"m.ivy: line 2: {UNKNOWN_SYMBOL}",
        meanwhile=edit_and_undo,
    )
    await editor.save()
    shown = ["unknown symbol: undefinedthing"]
    assert await editor.shown_from_ivy() == [shown] * 3
    versions = {published.version for published in editor.published_with_ivys()}
    assert versions == {editor.doc.version} == {3}, "the text's version by now"


@each_mistake
@pytest.mark.asyncio
async def test_an_edit_during_a_verify_leaves_neither(text, printed):
    async def fix():
        doc.source = FIXED
        doc.version += 1

    server, verify, doc = _verifying(text, printed, meanwhile=fix)
    await verify()
    entry = server.diagnostic_cache.get("file:///ws/m.ivy")
    assert entry.deep_diagnostics is None, "no check of this text"
    for shown in (_published_by(server), entry.diagnostics):
        assert _errors(shown) == []


class _EditedDuringTheParse(IvyParserWrapper):
    """A parser whose first parse ends after the document was edited."""

    def __init__(self, edit) -> None:
        super().__init__()
        self._edits = [edit]

    def parse(self, source, filename):
        result = super().parse(source, filename)
        while self._edits:
            self._edits.pop()()
        return result


@each_mistake
@pytest.mark.asyncio
async def test_an_edit_after_a_verifys_run_keeps_its_own_diagnostics(text, printed):
    """Ivy has ended, and the server's own list of the old text is being made."""
    uri = "file:///ws/m.ivy"

    def fix():
        doc.source = FIXED
        doc.version += 1
        server.diagnostic_cache.update_fast(uri, FIXED, [])

    server, verify, doc = _verifying(text, printed)
    server.parser = _EditedDuringTheParse(fix)
    result = await verify()
    assert result["diagnosticCount"] == 1, "the reply still tells what Ivy found"
    assert server.diagnostic_cache.get_merged_for_text(uri, FIXED)[1] == []
    server.text_document_publish_diagnostics.assert_not_called()


@pytest.mark.asyncio
async def test_an_edit_undone_after_a_verifys_run_shows_the_current_version():
    def edit_and_undo():
        doc.version += 2

    server, verify, doc = _verifying(SYNTAX, SYNTAX_PRINTED)
    server.parser = _EditedDuringTheParse(edit_and_undo)
    await verify()
    published = server.text_document_publish_diagnostics.call_args.args[0]
    assert published.version == doc.version == 3
    assert _errors(published.diagnostics)


class _FileEditor(_Editor):
    """A file open in a mock server that has every handler, and no check target.

    A verify opens the file itself, and a save starts no check of its own.
    """

    #: What the file has before the document's text: a byte order mark, or nothing.
    mark = ""

    def __init__(self, path: Path, text: str, *printed: str, meanwhile=None) -> None:
        self.path = path
        self.uri = f"file://{path}"
        self.server, commands, _ = registered_handlers(
            _RunDuringWhich(*printed, meanwhile=meanwhile)
        )
        self.server.parser = IvyParserWrapper()
        self.server.indexer = None
        self.server.semantic_model = None
        self.server.analysis_pipeline = None
        self._handlers = {**commands, **diagnostics_handlers(self.server)[0]}
        self.doc = MagicMock(source=text, version=1, uri=self.uri)
        self.server.workspace.get_text_document.return_value = self.doc
        self.server.workspace.text_documents = {self.uri: self.doc}

    async def verify(self) -> dict:
        """Verify the document, as the editor's command does."""
        params = {"textDocument": {"uri": self.uri}, "workDoneToken": None}
        return await self._handlers["ivy/verify"](namedtuple_params(params))

    async def set_active_test(self) -> None:
        """Choose no test, which publishes the open documents again."""
        self.server.indexer = SimpleNamespace(
            requirement_graph=ScopedRequirementModel(),
            resolver=IncludeResolver(str(self.path.parent)),
        )
        await self._handlers["ivy/setActiveTest"](namedtuple_params({"testFile": None}))

    async def start_save(self) -> None:
        """Write the document's text to the file, and tell the server."""
        self.path.write_bytes((self.mark + self.doc.source).encode())
        await self._send(lsp.TEXT_DOCUMENT_DID_SAVE)

    async def save(self) -> None:
        await self.start_save()
        await self._end_of_background_work()


@pytest.mark.parametrize("command", ["ivy/verify", "ivy/setActiveTest"])
@pytest.mark.asyncio
async def test_a_command_clears_an_included_file_that_was_mended(command, tmp_path):
    """The document's new list reports no error there, whichever way it was made."""
    path, low = tmp_path / "m.ivy", tmp_path / "low.ivy"
    low.write_text(SYNTAX)
    editor = _FileEditor(path, "#lang ivy1.7\ninclude low\n")
    await editor.save()
    low.write_text(FIXED)
    if command == "ivy/verify":
        await editor.verify()
    else:
        await editor.set_active_test()
    calls = editor.server.text_document_publish_diagnostics.call_args_list
    published = [c.args[0] for c in calls if c.args[0].uri == low.resolve().as_uri()]
    assert [len(p.diagnostics) for p in published] == [1, 0]


@each_mistake
@pytest.mark.asyncio
async def test_a_save_drops_what_a_verify_said_of_the_older_file(
    text, printed, tmp_path
):
    """The verify ran beside an unsaved fix, so Ivy read the text before it."""
    path = tmp_path / "m.ivy"
    path.write_text(text)
    editor = _FileEditor(path, FIXED, printed)
    await editor.verify()
    old = [d.message for d in _ivys(printed)]
    assert await editor.shown_from_ivy() == [old] * 3

    editor.server.ask_for_new_pull.reset_mock()
    await editor.start_save()
    editor.server.ask_for_new_pull.assert_called_once_with()
    assert await editor.shown_from_ivy() == [[]] * 3


@pytest.mark.asyncio
async def test_a_save_with_nothing_to_drop_asks_for_one_new_pull(tmp_path):
    """The one that ends every save's work: a drop would ask for one more."""
    path = tmp_path / "m.ivy"
    path.write_text(SYNTAX)
    editor = _FileEditor(path, SYNTAX, SYNTAX_PRINTED)
    await editor.settled_change(FIXED)
    asked = []
    for verified in (False, True, False):
        if verified:
            path.write_text(SYNTAX)
            await editor.verify()
        editor.server.ask_for_new_pull.reset_mock()
        await editor.save()
        asked.append(editor.server.ask_for_new_pull.call_count)
    assert asked == [1, 2, 1]


@pytest.mark.asyncio
async def test_the_older_files_error_goes_after_the_servers_own_list_is_made_again(
    tmp_path,
):
    """A list made again for the same text keeps Ivy's, and what it was made from."""
    path = tmp_path / "m.ivy"
    path.write_text(SYNTAX)
    editor = _FileEditor(path, FIXED, SYNTAX_PRINTED)
    await editor.verify()
    editor.server.diagnostic_cache.update_fast(editor.uri, FIXED, [])
    assert len(_from_ivy(await editor.pulled())) == 1
    await editor.save()
    assert _from_ivy(await editor.pulled()) == []


@pytest.mark.parametrize(
    "text, mark",
    [
        (FIXED, ""),
        (FIXED.replace("\n", "\r\n"), ""),
        (FIXED.replace("\n", "\r"), ""),
        (FIXED, "\ufeff"),
        ("\ufeff" + FIXED, ""),
    ],
    ids=["lf", "crlf", "lone-cr", "file-with-a-mark", "both-with-a-mark"],
)
@pytest.mark.asyncio
async def test_a_save_keeps_what_a_verify_said_of_the_documents_own_text(
    text, mark, tmp_path
):
    """An editor may leave the file's byte order mark out of the document."""
    path = tmp_path / "m.ivy"
    path.write_bytes((mark + text).encode())
    editor = _FileEditor(path, text, f"m.ivy: line 2: {UNKNOWN_SYMBOL}")
    editor.mark = mark
    await editor.verify()
    await editor.save()
    kept = ["unknown symbol: undefinedthing"]
    assert await editor.shown_from_ivy() == [kept] * 3


@pytest.mark.asyncio
async def test_a_new_active_test_keeps_what_a_verify_said_of_the_text(tmp_path):
    """The document is published again, and its text is the one Ivy read."""
    path = tmp_path / "m.ivy"
    path.write_text(FIXED)
    editor = _FileEditor(path, FIXED, f"m.ivy: line 2: {UNKNOWN_SYMBOL}")
    await editor.verify()
    await editor.set_active_test()
    assert _from_ivy(editor.published()) == ["unknown symbol: undefinedthing"]
    assert editor.published() == (await editor.pulled())


@pytest.mark.asyncio
async def test_a_verify_after_the_save_of_a_fix_is_kept_by_the_next_save(tmp_path):
    path = tmp_path / "m.ivy"
    path.write_text(SYNTAX)
    editor = _FileEditor(path, FIXED, f"m.ivy: line 2: {UNKNOWN_SYMBOL}")
    await editor.verify()
    await editor.save()
    await editor.verify()
    await editor.save()
    assert _from_ivy(await editor.pulled()) == ["unknown symbol: undefinedthing"]


@each_mistake
@pytest.mark.asyncio
async def test_a_save_during_a_verify_leaves_neither(text, printed, tmp_path):
    """Whether Ivy read the file before the save or after it is not known."""

    async def save():
        await editor.start_save()

    path = tmp_path / "m.ivy"
    path.write_text(text)
    editor = _FileEditor(path, FIXED, printed, meanwhile=save)
    result = await editor.verify()
    assert result["diagnosticCount"] == 1, "the reply still tells what Ivy found"
    assert await editor.shown_from_ivy() == [[]] * 3


@pytest.mark.parametrize("saved_again", [True, False], ids=["saved-again", "not-saved"])
@pytest.mark.asyncio
async def test_an_edit_saved_and_undone_during_a_verify_leaves_neither(
    saved_again, tmp_path
):
    """The document ends as it began, and Ivy may have read the text between."""

    async def save_an_edit_and_undo_it():
        await editor.change(SYNTAX)
        await editor.start_save()
        await editor.change(FIXED)
        if saved_again:
            await editor.start_save()

    path = tmp_path / "m.ivy"
    path.write_text(FIXED)
    editor = _FileEditor(
        path, FIXED, SYNTAX_PRINTED, meanwhile=save_an_edit_and_undo_it
    )
    result = await editor.verify()
    assert result["diagnosticCount"] == 1, "the reply still tells what Ivy found"
    assert await editor.shown_from_ivy() == [[]] * 3


@pytest.mark.asyncio
async def test_a_save_of_the_same_text_during_a_verify_keeps_what_ivy_said(tmp_path):
    """Ivy read that text whether it opened the file before the save or after it."""

    async def save():
        await editor.start_save()

    path = tmp_path / "m.ivy"
    path.write_text(FIXED)
    editor = _FileEditor(
        path, FIXED, f"m.ivy: line 2: {UNKNOWN_SYMBOL}", meanwhile=save
    )
    await editor.verify()
    await editor.save()
    shown = ["unknown symbol: undefinedthing"]
    assert await editor.shown_from_ivy() == [shown] * 3


@pytest.mark.asyncio
async def test_a_verify_after_a_saved_edit_was_undone_is_kept(tmp_path):
    """Only a save during the run puts its reading in doubt, not an earlier one."""
    path = tmp_path / "m.ivy"
    path.write_text(FIXED)
    editor = _FileEditor(path, FIXED, f"m.ivy: line 2: {UNKNOWN_SYMBOL}")
    await editor.change(SYNTAX)
    await editor.save()
    await editor.change(FIXED)
    await editor.save()
    await editor.verify()
    await editor.save()
    shown = ["unknown symbol: undefinedthing"]
    assert await editor.shown_from_ivy() == [shown] * 3


def test_a_watch_holds_its_own_documents_saves_while_it_runs():
    cache = DiagnosticCache()
    with cache.watch_saves("u") as during:
        cache.note_save("another", SYNTAX)
        cache.note_save("u", FIXED)
    cache.note_save("u", MISSING)
    assert during == {FIXED}


def test_a_verify_that_is_collected_while_the_cache_is_written_ends_its_watch():
    """Python collects it on the thread that writes, which holds the cache's lock."""
    cache, watched, lost = DiagnosticCache(), [], []

    @types.coroutine
    def wait_for_ivy():
        yield

    async def verify():
        with cache.watch_saves("u") as texts:
            watched.append(texts)
            await wait_for_ivy()

    class Collecting:
        """The cache asks for its repr while it holds the lock."""

        def __repr__(self):
            lost.clear()
            return "collected"

    written = _ivys(f"m.ivy: line 2: {UNKNOWN_SYMBOL}")
    written[0].data = Collecting()
    lost.append(verify())
    lost[0].send(None)
    writer = threading.Thread(
        target=cache.update_fast, args=("u", FIXED, written), daemon=True
    )
    writer.start()
    writer.join(timeout=10)
    assert not writer.is_alive()
    cache.note_save("u", FIXED)
    assert (lost, watched) == ([], [set()])


@pytest.mark.asyncio
async def test_a_verify_a_save_overtook_shows_what_the_saves_own_check_found(tmp_path):
    found = _ivys(f"m.ivy: line 2: {UNKNOWN_SYMBOL}")

    async def save_and_check():
        await editor.start_save()
        editor.server.diagnostic_cache.update_deep(editor.uri, found)

    path = tmp_path / "m.ivy"
    path.write_text(SYNTAX)
    editor = _FileEditor(path, FIXED, SYNTAX_PRINTED, meanwhile=save_and_check)
    await editor.verify()
    shown = ["unknown symbol: undefinedthing"]
    assert await editor.shown_from_ivy() == [shown] * 3


@pytest.mark.asyncio
async def test_a_file_that_changed_during_a_verify_loses_ivys_error_at_a_save(tmp_path):
    """Another program wrote the file, so Ivy may have read that text."""

    async def write():
        path.write_text(SYNTAX)

    path = tmp_path / "m.ivy"
    path.write_text(FIXED)
    editor = _FileEditor(path, FIXED, SYNTAX_PRINTED, meanwhile=write)
    await editor.verify()
    assert len(_from_ivy(await editor.pulled())) == 1
    await editor.save()
    assert _from_ivy(await editor.pulled()) == []


@pytest.mark.parametrize("on_disk", [None, b"relation \xff\n"], ids=["gone", "bytes"])
@pytest.mark.asyncio
async def test_a_verify_answers_when_the_file_cannot_be_read_as_text(on_disk, tmp_path):
    path = tmp_path / "m.ivy"
    if on_disk is not None:
        path.write_bytes(on_disk)
    editor = _FileEditor(path, FIXED, SYNTAX_PRINTED)
    assert (await editor.verify())["diagnosticCount"] == 1
    assert len(_from_ivy(await editor.pulled())) == 1
    await editor.save()
    assert _from_ivy(await editor.pulled()) == []


def test_a_missing_include_that_appears_leaves_neither(tmp_path):
    """The document's text stays the same: the fix is a new file beside it."""
    cache = DiagnosticCache()
    other = f"m.ivy: line 2: {UNKNOWN_SYMBOL}"
    cache.update_fast("u", MISSING, _own(MISSING, tmp_path))
    cache.update_deep("u", _ivys(MISSING_PRINTED, other))
    (tmp_path / "nope.ivy").write_text("#lang ivy1.7\n")

    now = _own(MISSING, tmp_path)
    cache.update_fast("u", MISSING, now)

    assert _errors(now) == []
    _rid, shown = cache.get_merged("u")
    assert _from_ivy(shown) == ["unknown symbol: undefinedthing"]


@pytest.mark.asyncio
async def test_a_missing_include_that_appears_while_ivy_checks_leaves_neither(
    monkeypatch, tmp_path
):
    """The file's arrival has the document's own list made again before Ivy ends."""

    async def arrive():
        (tmp_path / "nope.ivy").write_text("#lang ivy1.7\n")
        editor.server.diagnostic_cache.update_fast(
            editor.uri, MISSING, _own(MISSING, tmp_path)
        )

    editor = _Editor(monkeypatch, MISSING, MISSING_PRINTED, meanwhile=arrive)
    await editor.save()
    assert _errors(editor.published()) == []
    assert _errors(await editor.pulled()) == []


def test_an_include_that_is_still_missing_leaves_the_entry_as_it_was(tmp_path):
    cache = DiagnosticCache()
    cache.update_fast("u", MISSING, _own(MISSING, tmp_path))
    stored = cache.update_deep("u", _ivys(MISSING_PRINTED))
    assert cache.update_fast("u", MISSING, _own(MISSING, tmp_path)) == stored


def _near_misses(diagnostics) -> list[lsp.Diagnostic]:
    """The ``Did you mean ...`` errors among *diagnostics*."""
    return [d for d in diagnostics if d.code == "ivy.include.nearMiss"]


def test_a_missing_include_stays_when_a_file_with_a_like_name_appears(tmp_path):
    """The server's error gains a suggestion, and the include is still missing."""
    text = MISSING.replace("nope", "nearr")
    cache = DiagnosticCache()
    before = _own(text, tmp_path, parser=False)
    assert _errors(before) and _near_misses(before) == []
    cache.update_fast("u", text, before)
    cache.update_deep("u", _ivys(MISSING_PRINTED.replace("nope", "nearr")))
    (tmp_path / "near.ivy").write_text("#lang ivy1.7\n")

    now = _own(text, tmp_path, parser=False)
    assert _errors(now) == _near_misses(now) and len(now) == len(before)
    cache.update_fast("u", text, now)

    _rid, shown = cache.get_merged("u")
    assert _errors(shown) == _near_misses(now), "Ivy's own repeats it"

    (tmp_path / "nearr.ivy").write_text("#lang ivy1.7\n")
    cache.update_fast("u", text, _own(text, tmp_path, parser=False))
    _rid, shown = cache.get_merged("u")
    assert _errors(shown) == [], "the include is found"


def test_a_near_miss_on_another_line_keeps_no_found_include(tmp_path):
    text = MISSING + "include nearr\n"
    cache = DiagnosticCache()
    (tmp_path / "near.ivy").write_text("#lang ivy1.7\n")
    cache.update_fast("u", text, _own(text, tmp_path, parser=False))
    cache.update_deep("u", _ivys(MISSING_PRINTED))
    (tmp_path / "nope.ivy").write_text("#lang ivy1.7\n")

    now = _own(text, tmp_path, parser=False)
    assert [d.range.start.line for d in _near_misses(now)] == [3]
    cache.update_fast("u", text, now)

    _rid, shown = cache.get_merged("u")
    assert _from_ivy(shown) == []


@pytest.mark.parametrize(
    "printed",
    [
        MISSING_PRINTED.replace("nope", "nearr").replace("line 3", "line 5"),
        MISSING_PRINTED.replace("nope", "nada"),
    ],
    ids=["another-line", "another-include"],
)
def test_a_near_miss_that_is_found_takes_no_other_error_with_it(printed, tmp_path):
    text = MISSING.replace("nope", "nearr")
    cache = DiagnosticCache()
    (tmp_path / "near.ivy").write_text("#lang ivy1.7\n")
    before = _own(text, tmp_path, parser=False)
    assert [d.range.start.line for d in _near_misses(before)] == [2]
    cache.update_fast("u", text, before)
    cache.update_deep("u", _ivys(printed))
    (tmp_path / "nearr.ivy").write_text("#lang ivy1.7\n")

    now = _own(text, tmp_path, parser=False)
    assert _near_misses(now) == []
    cache.update_fast("u", text, now)

    _rid, shown = cache.get_merged("u")
    assert _from_ivy(shown) == [d.message for d in _ivys(printed)]


def test_a_missing_include_the_server_never_saw_stays(tmp_path):
    cache = DiagnosticCache()
    cache.update_fast("u", MISSING, [])
    cache.update_deep("u", _ivys(MISSING_PRINTED))
    cache.update_fast("u", MISSING, [])
    _rid, shown = cache.get_merged("u")
    assert len(_from_ivy(shown)) == 1


def test_ivys_syntax_error_comes_back_when_the_servers_own_list_loses_it(tmp_path):
    """The same text holds the same error, so a list without it is incomplete."""
    cache = DiagnosticCache()
    cache.update_fast("u", SYNTAX, _own(SYNTAX, tmp_path))
    cache.update_deep("u", _ivys(SYNTAX_PRINTED))
    cache.update_fast("u", SYNTAX, _own(SYNTAX, tmp_path, parser=False))
    _rid, shown = cache.get_merged("u")
    assert _from_ivy(shown) == ["token '=': syntax error"]
