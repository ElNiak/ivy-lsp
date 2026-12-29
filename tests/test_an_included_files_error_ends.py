"""The life of an error that is shown on an included file.

An open document reports the errors of the files it includes, and each is pushed
on its own file. At every end the file shows what the open documents report, and
nothing else: no error stands that none of them reports, and none is lost.
"""

from __future__ import annotations

import asyncio
import functools
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from ivy_lsp.lsp.diagnostics import publisher
from ivy_lsp.mcp.context import ToolContext
from tests.helpers.include_editor import IncludeEditor

pytestmark = pytest.mark.unit

#: The texts a step can put in a file.
TEXTS = {
    "fine": "#lang ivy1.7\n",
    "includes-nothing": "#lang ivy1.7\ntype u\n",
    "broken": "#lang ivy1.7\nrelation r\nrelation = q\n",
    "broken-lower": "#lang ivy1.7\nrelation r\n\n\n\nrelation = q\n",
    "includes-low": "#lang ivy1.7\ninclude low\n",
    "includes-low-and-more": "#lang ivy1.7\ninclude low\ntype t\n",
    "includes-mid": "#lang ivy1.7\ninclude mid\n",
    "includes-mid-and-more": "#lang ivy1.7\ninclude mid\ntype t\n",
    "includes-low-and-broken": "#lang ivy1.7\ninclude low\nrelation = q\n",
    "broken-above-its-include": "#lang ivy1.7\nrelation = q\ninclude low\n",
    "not-utf-8": "#lang ivy1.7\n# caf\xe9\n",
    "defines-q": "#lang ivy1.7\nmodule q(t) = { relation r(X:t) }\n",
    "defines-q-of-two": "#lang ivy1.7\nmodule q(t,u) = { relation r(X:t,Y:u) }\n",
    # The parser sees that ``q`` is misused only where ``q`` is known: in a document
    # that includes both files, not in this file read alone.
    "misuses-q": "#lang ivy1.7\ntype a\ninstance i : q(a,a)\n",
    "misuses-q-and-more": "#lang ivy1.7\ntype a\ninstance i : q(a,a)\ntype b\n",
    "includes-low-and-misuses-q": (
        "#lang ivy1.7\ninclude low\ntype a\ninstance i : q(a,a)\n"
    ),
    "includes-lib-and-low": "#lang ivy1.7\ninclude lib\ninclude low\n",
    "includes-lib-and-low-and-more": (
        "#lang ivy1.7\ninclude lib\ninclude low\ntype t\n"
    ),
    "includes-lib-and-mid": "#lang ivy1.7\ninclude lib\ninclude mid\n",
    "includes-lib-and-mid-and-more": (
        "#lang ivy1.7\ninclude lib\ninclude mid\ntype t\n"
    ),
}

#: What each file holds at the start.
FILES = {
    "low": "broken",
    "mid": "includes-low",
    "m": "includes-low",
    "k": "includes-low",
    "n": "fine",
    "lib": "defines-q",
}

#: The events of each life, in order. ``disk`` writes a file outside the editor.
LIVES = {
    "document-opened-and-closed": ["open m", "close m"],
    "document-loses-its-include": ["open m", "edit m fine", "save m", "close m"],
    "document-gets-its-include-unsaved": ["open n", "edit n includes-low", "close n"],
    "mended-in-the-editor": [
        *("open m", "open low", "edit low fine", "save low", "close low"),
        *("save m", "close m"),
    ],
    "mended-beside-an-unsaved-document": [
        *("open m", "edit m includes-low-and-more", "open low", "edit low fine"),
        *("save low", "close low", "close m"),
    ],
    "mended-then-broken-again-beside-an-unsaved-document": [
        *("open m", "edit m includes-low-and-more", "open low", "edit low fine"),
        *("save low", "edit low broken", "save low", "close low", "close m"),
    ],
    "saved-unchanged-once-the-index-has-read-it": [
        *("disk low misuses-q", "disk m includes-lib-and-low", "open low", "close low"),
        *("open m", "edit m includes-lib-and-low-and-more", "open low", "save low"),
        *("close low", "save m", "close m"),
    ],
    "mended-beside-an-unsaved-include": [
        *("open n", "edit n includes-low", "open low", "edit low fine"),
        *("save low", "close low", "close n"),
    ],
    "moved-beside-an-unsaved-document": [
        *("open m", "edit m includes-low-and-more", "open low"),
        *("edit low broken-lower", "save low", "close low", "save m", "close m"),
    ],
    "moved-beside-a-document-that-reports-another-file": [
        *("disk mid broken", "disk k includes-mid", "open k", "open m"),
        *("edit m includes-low-and-more", "open low", "edit low broken-lower"),
        *("save low", "close low", "close m", "close k"),
    ],
    # Once mended, ``mid.ivy`` has one error, on its include of ``low.ivy``, and no
    # document reports that one in it. The parser stops at the first error, so ``m``
    # does not report ``low.ivy`` yet; ``k`` does.
    "mended-above-the-include-of-a-broken-file": [
        *("disk mid broken-above-its-include", "disk m includes-mid", "open k"),
        *("open m", "edit m includes-mid-and-more", "open mid"),
        *("edit mid includes-low", "save mid", "close mid", "close m", "close k"),
    ],
    # The index cannot read ``low.ivy``, so it has no errors of the file's own.
    "written-in-another-encoding-then-opened": [
        *("open m", "edit m includes-low-and-more", "disk low not-utf-8"),
        *("open low not-utf-8", "close low", "close m"),
    ],
    "broken-beside-an-unsaved-document": [
        *("disk low fine", "open m", "edit m includes-low-and-more", "open low"),
        *("edit low broken", "save low", "close low", "close m"),
    ],
    # The document alone sees the error, before and after the file is saved.
    "saved-with-another-text-and-the-same-error": [
        *("disk low misuses-q", "disk m includes-lib-and-low", "open m"),
        *("edit m includes-lib-and-low-and-more", "open low"),
        *("edit low misuses-q-and-more", "save low", "close low", "close m"),
    ],
    "what-it-includes-saved-and-the-same-error": [
        *("disk low fine", "disk mid includes-low-and-misuses-q"),
        *("disk m includes-lib-and-mid", "open m"),
        *("edit m includes-lib-and-mid-and-more", "open low"),
        *("edit low includes-nothing", "save low", "close low", "close m"),
    ],
    "mended-by-another-file": [
        *("disk low misuses-q", "disk m includes-lib-and-low", "open m"),
        *("edit m includes-lib-and-low-and-more", "open lib"),
        *("edit lib defines-q-of-two", "save lib", "close lib", "open low"),
        *("close low", "close m"),
    ],
    "out-of-the-documents-reach": [
        *("disk m includes-mid", "open m", "edit m includes-mid-and-more"),
        *("open mid", "edit mid fine", "save mid", "close mid"),
        *("open low", "edit low fine", "save low", "edit low broken", "save low"),
        *("close low", "close m"),
    ],
    "edit-of-the-file-given-up": [
        *("open m", "open low", "edit low fine", "close low", "close m"),
    ],
    "mended-outside-then-opened": [
        *("open m", "edit m includes-low-and-more", "disk low fine"),
        *("open low", "close low", "close m"),
    ],
    "mended-outside-then-the-document-saved": [
        *("open m", "disk low fine", "save m", "close m"),
    ],
    "mended-outside-then-a-verify": ["open m", "disk low fine", "verify m", "close m"],
    "mended-outside-then-a-refresh": ["open m", "disk low fine", "refresh", "close m"],
    "broken-outside-then-a-refresh": [
        *("disk low fine", "open m", "disk low broken", "refresh", "close m"),
    ],
    "mended-outside-then-a-reindex": ["open m", "disk low fine", "reindex", "close m"],
    "mended-outside-then-a-reindex-beside-an-unsaved-document": [
        *("open m", "edit m includes-low-and-more", "disk low fine", "reindex"),
        *("open low", "close low", "close m"),
    ],
    "mended-outside-then-the-cache-cleared": [
        *("open m", "disk low fine", "clearCache", "close m"),
    ],
    "broken-outside-then-a-reindex": [
        *("disk low fine", "open m", "disk low broken", "reindex", "close m"),
    ],
    "document-closed-during-a-reindex": ["open m", "reindex closing m"],
    "two-documents": [
        "open m",
        "open k",
        "close m",
        "open low",
        "close low",
        "close k",
    ],
    "two-includes-away": [
        *("disk m includes-mid", "open m", "open mid", "close mid", "open low"),
        *("edit low fine", "save low", "close low", "close m"),
    ],
    "document-closed-during-its-verify": ["open m", "verify m closing m"],
    "one-of-two-closed-during-its-verify": [
        *("open m", "open k", "verify m closing m", "close k"),
    ],
    "file-closed-during-its-verify": ["open low", "verify low closing low"],
    "file-of-an-open-document-closed-during-its-verify": [
        *("open m", "open low", "edit low fine", "verify low closing low", "close m"),
    ],
    "document-closed-during-a-refresh": ["open m", "refresh closing m"],
    "file-closed-during-a-refresh": ["open low", "refresh closing low"],
    "document-closed-while-the-files-save-reaches-it": [
        *("open m", "open low", "edit low broken-lower", "save low closing m"),
        "close low",
    ],
    "unsaved-document-closed-while-its-list-is-made-again": [
        *("disk low fine", "open m", "edit m includes-low-and-more", "open low"),
        *("edit low broken", "save low closing m", "close low"),
    ],
    "document-opened-again": ["open m", "close m", "open m", "close m"],
}


class _Life:
    """An editor that plays events, and tells what is shown wrongly after each."""

    def __init__(self, editor: IncludeEditor) -> None:
        self.editor = editor

    async def play(self, event: str) -> None:
        """Play *event*: a verb, a file's name and what the verb needs."""
        verb, *rest = event.split()
        if "closing" in rest:
            closed = f"{rest[-1]}.ivy"
            rest = rest[: rest.index("closing")]
            close = functools.partial(self.editor.close_now, closed)
            if verb == "verify":
                await self.editor.verify(f"{rest[0]}.ivy", meanwhile=close)
                return
            if verb in ("refresh", "reindex") or self.editor.is_unsaved(closed):
                self.editor.after_next_list_is_made(closed, close)
            else:
                self.editor.when_published_again(closed, close)
        if verb == "refresh":
            await self.editor.refresh()
        elif verb in ("reindex", "clearCache"):
            assert (await self.editor.reindex(f"ivy/{verb}"))["success"]
        elif verb == "disk":
            text = TEXTS[rest[1]].encode("latin-1")
            (self.editor.folder / f"{rest[0]}.ivy").write_bytes(text)
        else:
            act = getattr(self.editor, verb)
            await act(f"{rest[0]}.ivy", *(TEXTS[text] for text in rest[1:]))

    def shown_wrongly(self) -> dict[str, tuple]:
        """Each file whose errors differ from what they should be, with both."""
        wrong = {}
        for name in sorted(f"{stem}.ivy" for stem in FILES):
            shown = self.editor.shown_on(name)
            spare = set(shown) - {self.editor.uri(name)}
            if self.editor.is_open(name):
                right = self.editor.errors_now(name)
                seen = shown.get(self.editor.uri(name), [])
            else:
                right = self.editor.reported_in(name)
                seen = [error for errors in shown.values() for error in errors]
            if seen != right or spare:
                wrong[name] = (shown, right)
        return wrong


async def _play_all(life: _Life, events: list[str]) -> None:
    """Play *events*; what is shown must be right after each one in the editor.

    An open document's pull answers what was pushed for it last.
    """
    for number, event in enumerate(events):
        await life.play(event)
        if "closing" in event:
            assert not life.editor.is_open(f"{event.split()[-1]}.ivy")
        if not event.startswith("disk"):
            assert life.shown_wrongly() == {}, f"after {events[: number + 1]}"
            for name in filter(life.editor.is_open, (f"{stem}.ivy" for stem in FILES)):
                assert await life.editor.pull(name) == life.editor.lists(name)[-1]


def _write_files(folder: Path) -> None:
    folder.mkdir()
    for name, text in FILES.items():
        (folder / f"{name}.ivy").write_text(TEXTS[text])


@pytest.fixture(autouse=True)
def no_debounce(monkeypatch):
    """An edit is analysed at once, so that a life takes no wait."""
    monkeypatch.setenv("IVY_LSP_DEBOUNCE_DELAY", "0")


@pytest.fixture(
    params=["plain", "with-a-space #1 100%25", "link", "link-to-the-indexed-folder"]
)
def editor(request, tmp_path):
    """An editor on the files; a link leads it to them, or the server too."""
    named = there = tmp_path.resolve() / request.param
    if request.param.startswith("link"):
        there = tmp_path.resolve() / "there"
    _write_files(there)
    if there != named:
        named.symlink_to(there)
    indexed = there if request.param == "link-to-the-indexed-folder" else named
    with IncludeEditor(named, indexed) as made:
        yield made


@pytest.mark.parametrize("events", LIVES.values(), ids=LIVES.keys())
def test_a_file_shows_what_the_open_documents_report_in_it(events, editor):
    asyncio.run(_play_all(_Life(editor), events))


@pytest.mark.asyncio
async def test_a_reindex_that_fails_publishes_nothing(tmp_path, monkeypatch):
    folder = tmp_path.resolve() / "plain"
    _write_files(folder)
    with IncludeEditor(folder) as editor:
        await editor.open("m.ivy")
        before = len(editor.lists("m.ivy"))
        broken = Mock(side_effect=OSError("no disk"))
        monkeypatch.setattr(editor.server.indexer, "reindex", broken)
        assert await editor.reindex() == {"success": False, "message": "no disk"}
        assert len(editor.lists("m.ivy")) == before


@pytest.fixture
def two_addresses(tmp_path):
    """An editor on a folder that it knows by its own address and by a link's."""
    folder, link = tmp_path.resolve() / "there", tmp_path.resolve() / "link"
    _write_files(folder)
    link.symlink_to(folder)
    with IncludeEditor(link, folder) as made:
        yield made, folder, link


def test_a_file_opened_at_another_address_is_shown_at_that_one(two_addresses):
    """The errors stood below the link, and the client opens the file itself."""
    editor, folder, link = two_addresses

    async def live():
        for _ in ("first", "unchanged"):
            editor.folder = link
            await editor.open("m.ivy")
            assert list(editor.shown_on("low.ivy")) == [editor.uri("low.ivy")]
            editor.folder = folder
            await editor.open("low.ivy")
            assert list(editor.shown_on("low.ivy")) == [editor.uri("low.ivy")]
            await editor.close("low.ivy")
            assert list(editor.shown_on("low.ivy")) == [editor.uri("low.ivy")]
            editor.folder = link
            await editor.close("m.ivy")
            assert editor.shown_on("low.ivy") == {}

    asyncio.run(live())


def test_two_documents_at_two_addresses_share_the_one_it_is_shown_at(two_addresses):
    editor, folder, link = two_addresses

    async def live():
        await editor.open("m.ivy")
        address = editor.uri("low.ivy")
        editor.folder = folder
        await editor.open("k.ivy")
        assert list(editor.shown_on("low.ivy")) == [address]
        await editor.close("k.ivy")
        assert list(editor.shown_on("low.ivy")) == [address]
        editor.folder = link
        await editor.close("m.ivy")
        assert editor.shown_on("low.ivy") == {}

    asyncio.run(live())


@pytest.mark.parametrize("target", ["there/below", "elsewhere"])
def test_a_file_that_is_a_link_is_one_file_of_the_index(target, tmp_path, caplog):
    """The walk lists it by its real path, by which the events ask for it."""
    folder, real = tmp_path.resolve() / "there", tmp_path.resolve() / target / "q.ivy"
    _write_files(folder)
    real.parent.mkdir()
    real.write_text("#lang ivy1.7\ntype only_here\n")
    (folder / "q.ivy").symlink_to(real)

    with IncludeEditor(folder) as editor:
        listed = editor.server.indexer.get_all_ivy_file_paths()
        assert listed.count(str(real)) == 1
        assert "collision:" not in caplog.text

        def places(symbol: str) -> list[str]:
            found = editor.server.indexer.lookup_symbol(symbol)
            return [place.filepath for place in found]

        async def live():
            await editor.open("q.ivy")
            assert places("only_here") == [str(real)]
            await editor.edit("q.ivy", "#lang ivy1.7\ntype another\n")
            await editor.save("q.ivy")
            assert (places("only_here"), places("another")) == ([], [str(real)])

        asyncio.run(live())


@pytest.mark.parametrize(
    "cause",
    [
        *("open", "open again", "edit", "save", "save of low", "save beside an edit"),
        *("verify", "refresh", "pull"),
    ],
)
def test_the_include_line_points_at_the_clients_address(cause, editor):
    async def live():
        if cause == "pull":
            await editor.pull("m.ivy")
        else:
            await editor.open("m.ivy")
        if cause == "open again":
            await editor.close("m.ivy")
            await editor.open("m.ivy")
        elif cause in ("edit", "save beside an edit"):
            await editor.edit("m.ivy", TEXTS["includes-low-and-more"])
        elif cause == "save":
            await editor.save("m.ivy")
        elif cause == "verify":
            await editor.verify("m.ivy")
        elif cause == "refresh":
            await editor.refresh()
        if cause.startswith("save") and cause != "save":
            await editor.open("low.ivy")
            await editor.edit("low.ivy", TEXTS["broken-lower"])
            await editor.save("low.ivy")
        _id, given = editor.server.diagnostic_cache.get_merged(editor.uri("m.ivy"))
        assert {
            place.location.uri for each in given for place in each.related_information
        } == {editor.uri("low.ivy")}

    asyncio.run(live())


def test_an_opened_file_has_one_place_in_the_index(editor):
    """However the client spells its path: the scan has read it by its real one."""
    (editor.folder / "n.ivy").write_text("#lang ivy1.7\ntype only_here\n")

    async def live():
        await editor.reindex()
        await editor.open("n.ivy")

    asyncio.run(live())
    found = editor.server.indexer.lookup_symbol("only_here")
    assert [place.filepath for place in found] == [
        str((editor.folder / "n.ivy").resolve())
    ]


def test_a_verify_of_a_document_that_is_not_open_shows_nothing_elsewhere(editor):
    """No close would take the errors away from the file it includes."""

    async def live():
        await editor.verify("m.ivy")
        assert editor.lists("m.ivy")[-1] != []
        assert editor.shown_on("low.ivy") == {}

    asyncio.run(live())


@pytest.mark.parametrize("unsaved", [False, True], ids=["saved", "unsaved"])
def test_a_reported_error_goes_before_the_other_includers_are_read(unsaved, editor):
    """Many files can include the mended one, and reading them all takes long."""
    indexer = editor.server.indexer
    read_includers, seen = indexer.reindex_includers, []

    def note_and_read(*args):
        seen.append(editor.lists("m.ivy")[-1])
        return read_includers(*args)

    async def live():
        await editor.open("m.ivy")
        if unsaved:
            await editor.edit("m.ivy", TEXTS["includes-low-and-more"])
        assert editor.lists("m.ivy")[-1] != []
        await editor.open("low.ivy")
        await editor.edit("low.ivy", TEXTS["fine"])
        indexer.reindex_includers = note_and_read
        await editor.save("low.ivy")
        assert seen == [[]]

    asyncio.run(live())


def test_a_newer_save_overtakes_the_lists_that_an_older_one_makes(editor):
    """The older save's list of ``m`` is dropped, and it makes none of ``k``."""

    async def mended():
        while editor.lists("m.ivy")[-1] != []:
            await asyncio.sleep(0)

    async def save_it_mended():
        await editor.edit_now("low.ivy", TEXTS["fine"])
        await editor.save_now("low.ivy")
        await asyncio.wait_for(mended(), 10)

    async def live():
        for name in ("m.ivy", "k.ivy"):
            await editor.open(name)
            await editor.edit(name, TEXTS["includes-low-and-more"])
        await editor.open("low.ivy")
        await editor.edit("low.ivy", TEXTS["broken-lower"])
        made = len(editor.lists("k.ivy"))
        editor.after_next_list_is_made("m.ivy", save_it_mended)
        await editor.save("low.ivy")
        assert editor.lists("m.ivy")[-1] == editor.lists("k.ivy")[-1] == []
        assert len(editor.lists("k.ivy")) == made + 1

    asyncio.run(live())


def test_a_list_from_an_older_parse_does_not_keep_a_newer_one_away(editor):
    """``lib`` is saved meanwhile, which shows ``m`` from the index's old parse."""
    indexer = editor.server.indexer
    read_includers, seen = indexer.reindex_includers, []

    def note_and_read(*args):
        seen.append(editor.lists("m.ivy")[-1])
        return read_includers(*args)

    async def save_lib():
        lists = len(editor.lists("m.ivy"))
        await editor.save_now("lib.ivy")
        while len(editor.lists("m.ivy")) == lists:
            await asyncio.sleep(0)

    async def live():
        (editor.folder / "m.ivy").write_text(TEXTS["includes-lib-and-mid"])
        await editor.reindex()
        for name in ("m.ivy", "lib.ivy", "low.ivy"):
            await editor.open(name)
        await editor.edit("low.ivy", TEXTS["fine"])
        indexer.reindex_includers = note_and_read
        editor.after_next_list_is_made("m.ivy", save_lib)
        await editor.save("low.ivy")
        assert seen == [[]]

    asyncio.run(live())


def test_a_list_from_an_older_parse_does_not_take_a_newer_ones_place(
    editor, monkeypatch
):
    """``lib`` is saved first; its list of ``m`` is ready once ``low``'s is shown."""
    indexer, make = editor.server.indexer, publisher.compute_diagnostics
    read_includers, seen = indexer.reindex_includers, []
    begun, go = threading.Event(), threading.Event()

    def make_from_the_index_late(parser, *args):
        made = make(parser, *args)
        if parser is None and not go.is_set():
            begun.set()
            go.wait(10)
        return made

    def let_it_end_and_read(*args):
        go.set()
        time.sleep(0.3)
        seen.append(editor.lists("m.ivy")[-1])
        return read_includers(*args)

    async def live():
        (editor.folder / "m.ivy").write_text(TEXTS["includes-lib-and-mid"])
        await editor.reindex()
        for name in ("m.ivy", "lib.ivy", "low.ivy"):
            await editor.open(name)
        await editor.edit("low.ivy", TEXTS["fine"])
        monkeypatch.setattr(publisher, "compute_diagnostics", make_from_the_index_late)
        await editor.save_now("lib.ivy")
        assert await asyncio.to_thread(begun.wait, 10)
        indexer.reindex_includers = let_it_end_and_read
        await editor.save("low.ivy")
        assert seen == [[]]

    asyncio.run(live())


def test_a_list_made_again_of_a_text_that_was_edited_is_not_shown(editor):
    pushes = editor.server.text_document_publish_diagnostics.call_args_list
    before = []

    async def edit_it():
        await editor.edit_now("m.ivy", TEXTS["includes-nothing"])
        before.extend(pushes)

    async def live():
        await editor.open("m.ivy")
        await editor.edit("m.ivy", TEXTS["includes-low-and-more"])
        await editor.open("low.ivy")
        await editor.edit("low.ivy", TEXTS["broken-lower"])
        editor.after_next_list_is_made("m.ivy", edit_it)
        await editor.save("low.ivy")
        uri = editor.uri("m.ivy")
        later = [call.args[0] for call in pushes[len(before) :]]
        assert before
        assert {each.version for each in later if each.uri == uri} == {
            editor.server.workspace.get_text_document(uri).version
        }

    asyncio.run(live())


def test_an_unsaved_include_is_answered_once_its_file_is_there(editor):
    """No file on disk includes the new one: only the document does."""

    async def live():
        await editor.open("n.ivy")
        await editor.edit("n.ivy", "#lang ivy1.7\ninclude later\n")
        assert editor.lists("n.ivy")[-1] != []
        for name in ("another.ivy", "later.ivy"):
            (editor.folder / name).write_text(TEXTS["fine"])
        await editor.open("k.ivy")
        assert editor.lists("n.ivy")[-1] == []
        for name in ("another.ivy", "later.ivy"):
            (editor.folder / name).unlink()
        await editor.close("k.ivy")
        await editor.open("lib.ivy")
        assert editor.lists("n.ivy")[-1] != []

    asyncio.run(live())


def test_the_counted_text_report_names_files_from_the_workspaces_root(editor):
    async def live():
        await editor.open("m.ivy")
        counted = [
            str((editor.folder / name).resolve()) for name in ("low.ivy", "m.ivy")
        ]
        editor.server.analysis_pipeline = SimpleNamespace(
            counted_text_off_disk=lambda: counted
        )
        report = ToolContext.from_lsp_server(editor.server).counted_text_report()
        assert report["changed_on_disk"] == [{"path": "low.ivy"}]
        assert [each["path"] for each in report["unsaved_documents"]] == ["m.ivy"]

    asyncio.run(live())


def test_a_file_that_arrives_in_another_encoding_is_shown_to_its_includers(editor):
    async def live():
        (editor.folder / "n.ivy").write_text("#lang ivy1.7\ninclude later\n")
        await editor.open("n.ivy")
        unresolved = editor.lists("n.ivy")[-1]
        (editor.folder / "later.ivy").write_bytes(TEXTS["not-utf-8"].encode("latin-1"))
        await editor.open("k.ivy")
        assert editor.lists("n.ivy")[-1] == editor.errors_now("n.ivy") != unresolved

    asyncio.run(live())


def test_an_unsaved_document_sees_that_a_file_two_includes_away_is_gone(editor):
    (editor.folder / "m.ivy").write_text(TEXTS["includes-mid"])

    async def live():
        await editor.reindex()
        await editor.open("m.ivy")
        await editor.edit("m.ivy", TEXTS["includes-mid-and-more"])
        (editor.folder / "low.ivy").unlink()
        await editor.open("n.ivy")
        assert editor.lists("m.ivy")[-1] == editor.errors_now("m.ivy") != []
        assert editor.shown_on("mid.ivy") != {}

    asyncio.run(live())


def test_a_save_that_lost_the_parser_lock_reaches_an_unsaved_document(
    editor, monkeypatch
):
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())  # The retry waits for nothing.
    indexer = editor.server.indexer
    read_file = indexer.reindex_own_file

    def lose_the_lock(*_args):
        indexer.reindex_own_file = read_file
        raise TimeoutError("busy")

    async def live():
        await editor.open("m.ivy")
        await editor.edit("m.ivy", TEXTS["includes-low-and-more"])
        await editor.open("low.ivy")
        await editor.edit("low.ivy", TEXTS["fine"])
        indexer.reindex_own_file = lose_the_lock
        await editor.save("low.ivy")
        assert indexer.reindex_own_file == read_file
        assert editor.lists("m.ivy")[-1] == []

    asyncio.run(live())


@pytest.mark.parametrize("opened", [False, True], ids=["closed", "open"])
def test_the_errors_of_a_file_that_is_removed_go_with_it(opened, editor):
    """The document that reported them has unsaved text, so only a parse tells."""

    async def live():
        await editor.open("m.ivy")
        await editor.edit("m.ivy", TEXTS["includes-low-and-more"])
        if opened:
            await editor.open("low.ivy")
        (editor.folder / "low.ivy").unlink()
        await editor.open("n.ivy")
        if opened:
            await editor.close("low.ivy")
        assert editor.shown_on("low.ivy") == {}

    asyncio.run(live())


#: Lives in which the save of one file has others read or published again. The
#: index finds them by their include edges.
LIVES_OF_INCLUDERS = {
    "broken-in-the-editor": [
        *("disk low fine", "open m", "open low", "edit low broken", "save low"),
        *("close low", "close m"),
    ],
    # ``mid.ivy`` was mended outside, and a save of ``low.ivy`` reads it again.
    "read-again-with-what-it-includes": [
        *("disk low fine", "disk mid includes-low-and-broken", "disk m includes-mid"),
        *("open m", "edit m includes-mid-and-more", "open low"),
        *("edit low includes-nothing", "disk mid includes-low", "save low"),
    ],
    # ``mid.ivy`` keeps its text, and is right once ``low.ivy`` is.
    "mended-by-what-it-includes": [
        *("disk low defines-q", "disk mid includes-low-and-misuses-q"),
        *("disk m includes-mid", "open m", "edit m includes-mid-and-more", "open low"),
        *("edit low defines-q-of-two", "save low", "close low", "close m"),
    ],
}

#: Lives in which the index reads the same text of a file again. The scan of the
#: folder puts what it reads on record. The error is one that only the document
#: sees, so the file's own parse cannot tell it.
LIVES_OF_THE_SAME_TEXT = {
    "opened-and-closed": [
        *("disk low misuses-q", "disk m includes-lib-and-low", "reindex", "open m"),
        *("edit m includes-lib-and-low-and-more", "open low", "close low", "close m"),
    ],
    "saved-unchanged": [
        *("disk low misuses-q", "disk m includes-lib-and-low", "reindex", "open m"),
        *("edit m includes-lib-and-low-and-more", "open low", "save low"),
        *("close low", "close m"),
    ],
    "an-edit-given-up": [
        *("disk low misuses-q", "disk m includes-lib-and-low", "reindex", "open m"),
        *("edit m includes-lib-and-low-and-more", "open low"),
        *("edit low misuses-q-and-more", "close low", "close m"),
    ],
    "what-it-includes-opened-and-closed": [
        *("disk low fine", "disk mid includes-low-and-misuses-q"),
        *("disk m includes-lib-and-mid", "reindex", "open m"),
        *("edit m includes-lib-and-mid-and-more", "open mid", "close mid"),
        *("open low", "close low", "close m"),
    ],
}


@pytest.mark.parametrize(
    "events", LIVES_OF_INCLUDERS.values(), ids=LIVES_OF_INCLUDERS.keys()
)
def test_a_save_corrects_the_files_that_include_the_saved_one(events, editor):
    asyncio.run(_play_all(_Life(editor), events))


@pytest.mark.parametrize(
    "events", LIVES_OF_THE_SAME_TEXT.values(), ids=LIVES_OF_THE_SAME_TEXT.keys()
)
def test_a_file_read_with_the_same_text_keeps_its_errors(events, editor):
    asyncio.run(_play_all(_Life(editor), events))
