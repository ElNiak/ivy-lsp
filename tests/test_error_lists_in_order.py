"""Of two lists of one document, the one that read its includes later stays shown.

Lists are made on worker threads, so the older of two can be ready last. Many tests
hold one list back once it is made, let something else happen, and let the held list
go when all the work for that has ended.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import itertools
import os
import threading
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from lsprotocol import types as lsp

from ivy_lsp.core.indexer.include_resolver import IncludeResolver
from ivy_lsp.core.staging.flat import FlatStagingStrategy
from ivy_lsp.lsp import commands_helpers
from ivy_lsp.lsp.diagnostics import compute, publisher
from ivy_lsp.mcp.context import ToolContext
from tests.helpers.include_editor import IncludeEditor, errors_of
from tests.helpers.lsp_commands import namedtuple_params

pytestmark = pytest.mark.unit

FINE = "#lang ivy1.7\n"
BROKEN = "#lang ivy1.7\nrelation r\nrelation = q\n"
INCLUDES_LOW = "#lang ivy1.7\ninclude low\n"
WAIT = 60.0  # seconds: the bound on a wait that ends at once when the code is right


@pytest.fixture
def editor(tmp_path, monkeypatch):
    """An editor on ``m``, which includes ``low``; ``low`` is broken and open."""
    monkeypatch.setenv("IVY_LSP_DEBOUNCE_DELAY", "0")
    folder = tmp_path.resolve() / "files"
    folder.mkdir()
    (folder / "low.ivy").write_text(BROKEN)
    (folder / "m.ivy").write_text(INCLUDES_LOW)
    with IncludeEditor(folder) as made:
        yield made


@pytest.fixture
def hold_next_list(editor, monkeypatch):
    """Return a function that holds the next list made of a file, and acts meanwhile.

    It takes the file's name and what to await once the list is made. The list is
    given to the server when that has ended. Its ``lost`` names the file of each list
    whose parse lost the parser lock.
    """
    make = compute.compute_diagnostics
    held = {}

    def make_and_hold(parser, source, path, *rest, **kwargs):
        try:
            made = make(parser, source, path, *rest, **kwargs)
        except TimeoutError:
            hold.lost.append(os.path.basename(path))
            raise
        act, loop = held.pop(os.path.basename(path), (None, None))
        if act is not None:
            asyncio.run_coroutine_threadsafe(act(), loop).result()
        return made

    monkeypatch.setattr(compute, "compute_diagnostics", make_and_hold)
    monkeypatch.setattr(publisher, "compute_diagnostics", make_and_hold)

    def hold(name, act):
        held[name] = act, asyncio.get_running_loop()

    hold.lost = []
    return hold


def _note(message):
    place = lsp.Range(lsp.Position(0, 0), lsp.Position(0, 1))
    return lsp.Diagnostic(place, message, lsp.DiagnosticSeverity.Error)


async def _to_its_end(act):
    """Await *act*, and then all the work that the server began meanwhile."""
    others = asyncio.all_tasks()
    await act
    while running := asyncio.all_tasks() - others:
        await asyncio.wait(running)


async def _save_low(editor):
    """Save ``low``, and wait until the server's work for that save has ended."""
    await _to_its_end(editor.save_now("low.ivy"))


#: What makes a list of ``m``, and whether ``m`` is opened before.
LISTS = {
    "open": (lambda editor: editor.open("m.ivy"), []),
    "save": (lambda editor: editor.save("m.ivy"), ["open"]),
    "edit": (
        lambda editor: editor.edit("m.ivy", INCLUDES_LOW + "type t\n"),
        ["open"],
    ),
    "unchanged-open": (lambda editor: editor.open("m.ivy"), ["open", "close"]),
    "verify": (lambda editor: editor.verify("m.ivy"), ["open"]),
    "refresh": (lambda editor: editor.refresh(), ["open"]),
}


@pytest.mark.parametrize("make, before", LISTS.values(), ids=LISTS.keys())
def test_a_list_begun_before_an_include_was_saved_is_not_shown_after_the_newer_one(
    make, before, editor, hold_next_list
):
    async def save_and_close_low():
        await _save_low(editor)
        await editor.close_now("low.ivy")

    async def live():
        await editor.open("low.ivy")
        for event in before:
            await getattr(editor, event)("m.ivy")
        await editor.edit("low.ivy", FINE)
        hold_next_list("m.ivy", save_and_close_low)
        await make(editor)
        assert editor.errors_now("m.ivy") == []
        assert editor.lists("m.ivy")[-1] == await editor.pull("m.ivy") == []
        assert editor.shown_on("low.ivy") == {}

    asyncio.run(live())


async def _open_other(editor):
    """Open ``n``, at which the server looks at the folders; wait as ``_save_low``."""
    (editor.folder / "n.ivy").write_text(FINE)
    await _to_its_end(editor.open_now("n.ivy"))


@pytest.mark.parametrize("arrives", [True, False], ids=["arrives", "is-removed"])
def test_a_list_begun_before_an_include_came_or_went_is_not_shown_after_the_newer_one(
    arrives, editor, hold_next_list
):
    low = editor.folder / "low.ivy"

    async def change_low_outside():
        low.write_text(FINE) if arrives else low.unlink()
        await _open_other(editor)

    async def live():
        if arrives:
            low.unlink()
            await editor.reindex()
        hold_next_list("m.ivy", change_low_outside)
        await editor.open("m.ivy")
        assert (editor.errors_now("m.ivy") == []) == arrives
        assert editor.lists("m.ivy")[-1] == editor.errors_now("m.ivy")

    asyncio.run(live())


def test_an_overtaken_verify_does_not_miss_an_include_that_is_found(
    editor, hold_next_list
):
    missing = "error: module low.ivy not found in current directory or module path"
    editor.ivy.reply = replace(
        editor.ivy.reply, ok=False, output_lines=[f"m.ivy: line 2: {missing}"]
    )
    low = editor.folder / "low.ivy"
    low.unlink()

    async def low_arrives():
        low.write_text(FINE)
        await _open_other(editor)

    async def live():
        await editor.reindex()
        await editor.open("m.ivy")
        assert editor.lists("m.ivy")[-1] != []
        hold_next_list("m.ivy", low_arrives)
        await editor.verify("m.ivy")
        assert editor.lists("m.ivy")[-1] == []

    asyncio.run(live())


def test_a_list_is_not_shown_after_the_one_a_retry_made(
    editor, hold_next_list, monkeypatch
):
    """The save of ``low`` loses the parser lock once; its retry waits for nothing."""
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    indexer = editor.server.indexer
    read_file = indexer.reindex_own_file

    def lose_the_lock(*_args):
        indexer.reindex_own_file = read_file
        raise TimeoutError("busy")

    async def save_low():
        indexer.reindex_own_file = lose_the_lock
        await _save_low(editor)

    async def live():
        await editor.open("low.ivy")
        await editor.edit("low.ivy", FINE)
        hold_next_list("m.ivy", save_low)
        await editor.open("m.ivy")
        assert indexer.reindex_own_file == read_file
        assert editor.lists("m.ivy")[-1] == editor.errors_now("m.ivy") == []

    asyncio.run(live())


def test_of_two_passes_the_list_of_the_older_one_is_not_shown_last(
    editor, hold_next_list
):
    """``two`` is saved after the pass of ``low`` has parsed ``m``.

    The pass of ``two`` takes its number before the older pass begins its list.
    """
    (editor.folder / "low.ivy").write_text(FINE)
    (editor.folder / "two.ivy").write_text(FINE)
    (editor.folder / "mid.ivy").write_text("#lang ivy1.7\ninclude two\n")
    (editor.folder / "m.ivy").write_text(INCLUDES_LOW + "include mid\n")
    indexer = editor.server.indexer
    reindex = indexer.reindex_includers
    two_has_begun, two_goes_on = threading.Event(), threading.Event()
    work_for_two = set()

    async def save_two():
        others = asyncio.all_tasks()
        await editor.edit_now("two.ivy", BROKEN)
        await editor.save_now("two.ivy")
        work_for_two.update(asyncio.all_tasks() - others)

    async def let_two_end():
        two_goes_on.set()
        await asyncio.wait(work_for_two)

    async def live():
        loop = asyncio.get_running_loop()

        def reindex_in_turn(filepath, generation):
            if os.path.basename(filepath) == "two.ivy":
                two_has_begun.set()
                assert two_goes_on.wait(WAIT)
                return reindex(filepath, generation)
            result = reindex(filepath, generation)
            asyncio.run_coroutine_threadsafe(save_two(), loop).result()
            assert two_has_begun.wait(WAIT)
            return result

        await editor.reindex()
        for name in ("m.ivy", "low.ivy", "two.ivy"):
            await editor.open(name)
        assert editor.lists("m.ivy")[-1] == []
        await editor.edit("low.ivy", FINE + "type t\n")
        indexer.reindex_includers = reindex_in_turn
        hold_next_list("m.ivy", let_two_end)
        await editor.save("low.ivy")
        assert two_goes_on.is_set()
        assert editor.lists("m.ivy")[-1] == editor.errors_now("m.ivy") != []

    asyncio.run(live())


def test_an_older_list_does_not_take_the_place_of_a_verifys(editor, hold_next_list):
    async def verify_after_a_change_outside():
        (editor.folder / "low.ivy").write_text(FINE)
        await _to_its_end(editor.verify_now("m.ivy"))
        shown.append(editor.lists("m.ivy")[-1])

    async def live():
        hold_next_list("m.ivy", verify_after_a_change_outside)
        await editor.open("m.ivy")
        assert shown == [[]]
        assert editor.lists("m.ivy")[-1] == editor.errors_now("m.ivy") == []

    shown = []
    asyncio.run(live())


def test_a_list_of_an_old_parse_does_not_keep_one_with_a_lower_number_away(
    editor, hold_next_list
):
    """The unchanged open's list is begun later, from the parse the index held."""

    async def open_again():
        await editor.close_now("m.ivy")
        await _to_its_end(editor.open_now("m.ivy"))
        shown.append(editor.lists("m.ivy")[-1])

    async def live():
        await editor.open("m.ivy")
        (editor.folder / "low.ivy").write_text(FINE)
        hold_next_list("m.ivy", open_again)
        await editor.verify("m.ivy")
        assert len(shown) == 1 and shown[0] != []
        assert editor.lists("m.ivy")[-1] == editor.errors_now("m.ivy") == []

    shown = []
    asyncio.run(live())


def test_an_overtaken_list_keeps_what_its_own_analysis_found(editor, monkeypatch):
    """The newer list is made before the save's analysis has reached the model."""
    make, found = compute.compute_diagnostics, []

    class Pipeline:
        def analyze(self, _source, filepath, _trigger, parse_result=None):
            if os.path.basename(filepath) == "m.ivy" and trigger == ["save"]:
                trigger.clear()
                asyncio.run_coroutine_threadsafe(_save_low(editor), loop[0]).result()
                found.append("found by the analysis")
            return parse_result

        def is_file_analyzed(self, _filepath):
            return True

    def make_with_the_model(*args, **kwargs):
        return make(*args, **kwargs) + [_note(text) for text in found]

    trigger, loop = [], []
    editor.server.analysis_pipeline = Pipeline()
    monkeypatch.setattr(publisher, "compute_diagnostics", make_with_the_model)

    async def live():
        loop.append(asyncio.get_running_loop())
        await editor.open("m.ivy")
        await editor.open("low.ivy")
        await editor.edit("low.ivy", FINE)
        trigger.append("save")
        await editor.save("m.ivy")
        assert editor.lists("m.ivy")[-1] == [(1, "found by the analysis")]

    asyncio.run(live())


@pytest.mark.parametrize("ask", ["verify", "save"])
def test_what_ivy_said_is_shown_when_the_servers_own_list_is_overtaken(
    ask, editor, hold_next_list, monkeypatch
):
    monkeypatch.setattr(
        commands_helpers, "resolve_check_target", lambda _s, path, _t: path
    )
    editor.ivy.reply = replace(
        editor.ivy.reply, ok=False, output_lines=["m.ivy: line 1: error: from Ivy"]
    )

    async def live():
        await editor.open("m.ivy")
        await editor.open("low.ivy")
        await editor.edit("low.ivy", FINE)
        hold_next_list("m.ivy", lambda: _save_low(editor))
        await getattr(editor, ask)("m.ivy")
        assert editor.lists("m.ivy")[-1] == [(1, "from Ivy")]

    asyncio.run(live())


def test_a_list_of_an_older_parse_does_not_let_an_older_list_in():
    """The index's parse shown last was made before the shown list's own."""
    cache = publisher.DiagnosticCache()
    of_the_pass, older, newer = (cache.begin_list() for _ in range(3))
    cache.note_shown_list("file:///m.ivy", newer)
    cache.note_shown_list("file:///m.ivy", of_the_pass)
    assert cache.later_list_is_shown("file:///m.ivy", older)
    assert not cache.later_list_is_shown("file:///m.ivy", newer)


@pytest.fixture
def parses(editor, monkeypatch):
    """The texts parsed so far, and those whose next parses lose the parser lock."""
    parse = editor.server.parser.parse
    noted = SimpleNamespace(texts=[], to_lose=[])

    def parse_or_lose(source, filename):
        noted.texts.append(source)
        if source in noted.to_lose:
            noted.to_lose.remove(source)
            raise TimeoutError("busy")
        return parse(source, filename)

    monkeypatch.setattr(editor.server.parser, "parse", parse_or_lose)
    return noted


@pytest.fixture
def retry_waits(monkeypatch):
    """The waits of the retries. Each calls the next of ``acts``, and then ends."""
    acts, waits, sleep = [], [], asyncio.sleep

    async def no_wait(delay, *_args):
        if delay:
            waits.append(delay)
            if acts:
                await acts.pop(0)()
        await sleep(0)

    monkeypatch.setattr(asyncio, "sleep", no_wait)
    return SimpleNamespace(acts=acts, waits=waits)


#: What makes a list of ``m`` with an unsaved text, by a parse of that text.
UNSAVED = INCLUDES_LOW + "type t\n"
PARSED_FROM_THE_TEXT = {
    "opened": lambda editor: editor.open("m.ivy", UNSAVED),
    "edited": lambda editor: editor.edit("m.ivy", UNSAVED),
    "refreshed": lambda editor: editor.refresh(),
    "include-saved": lambda editor: editor.save("low.ivy"),
}


@pytest.mark.parametrize(
    "make", PARSED_FROM_THE_TEXT.values(), ids=PARSED_FROM_THE_TEXT.keys()
)
def test_the_list_of_an_unsaved_text_that_lost_the_parser_lock_is_made_later(
    make, editor, parses, retry_waits, request
):
    case = request.node.callspec.id

    async def live():
        await editor.open("low.ivy")
        if case != "opened":
            await editor.open("m.ivy")
        if case in ("refreshed", "include-saved"):
            await editor.edit("m.ivy", UNSAVED)
        await editor.edit("low.ivy", FINE)
        (editor.folder / "low.ivy").write_text(FINE)
        parses.to_lose = [UNSAVED, UNSAVED]
        await make(editor)
        assert parses.to_lose == []
        assert retry_waits.waits == [5.0, 15.0]
        assert editor.lists("m.ivy")[-1] == []

    asyncio.run(live())


def test_a_list_that_loses_the_parser_lock_each_time_is_given_up(
    editor, parses, retry_waits, caplog
):
    async def live():
        await editor.open("m.ivy")
        parses.to_lose = [UNSAVED] * 4
        await editor.edit("m.ivy", UNSAVED)
        assert retry_waits.waits == [5.0, 15.0, 30.0]

    asyncio.run(live())
    said = [r.message for r in caplog.records if "after 3 retries" in r.message]
    assert len(said) == 1 and said[0].count("m.ivy") == 1


#: What makes a lost list of ``m`` needless while its retry waits.
NEEDLESS = {
    "edited": lambda editor: editor.edit_now("m.ivy", UNSAVED + "type v\n"),
    "closed": lambda editor: editor.close_now("m.ivy"),
    "newer-list-shown": _save_low,
}


@pytest.mark.parametrize("make_needless", NEEDLESS.values(), ids=NEEDLESS.keys())
def test_a_lost_list_that_nothing_needs_any_more_is_not_made(
    make_needless, editor, parses, retry_waits
):
    before = []

    async def act():
        await make_needless(editor)
        before.append(parses.texts.count(UNSAVED))

    async def live():
        await editor.open("m.ivy")
        await editor.open("low.ivy")
        await editor.edit("low.ivy", FINE)
        parses.to_lose = [UNSAVED]
        retry_waits.acts.append(act)
        await editor.edit("m.ivy", UNSAVED)

    asyncio.run(live())
    assert [parses.texts.count(UNSAVED)] == before


def test_a_lost_list_of_an_older_text_does_not_stop_the_newer_ones_retry(
    editor, parses, retry_waits
):
    """The parse of the older text loses the lock while the newer one's retry waits."""
    newer = UNSAVED + "type v\n"
    lose, held = editor.server.parser.parse, []

    async def live():
        loop, retry_waiting = asyncio.get_running_loop(), asyncio.Event()

        async def edit_meanwhile():
            await editor.edit_now("m.ivy", newer)
            await asyncio.wait_for(retry_waiting.wait(), WAIT)

        async def wait_for_the_older_one():
            retry_waiting.set()
            await asyncio.wait({refreshed})

        def edit_and_lose(source, filename):
            if source == UNSAVED and not held:
                held.append(source)
                asyncio.run_coroutine_threadsafe(edit_meanwhile(), loop).result()
            return lose(source, filename)

        await editor.open("m.ivy", UNSAVED)
        editor.server.parser.parse = edit_and_lose
        parses.to_lose = [UNSAVED, newer]
        retry_waits.acts.append(wait_for_the_older_one)
        refreshed = asyncio.create_task(editor.refresh_now())
        await refreshed
        await editor.settle()
        assert parses.to_lose == []
        assert editor.lists("m.ivy")[-1] == editor.errors_now("m.ivy") != []

    asyncio.run(live())


def test_a_list_from_a_parse_before_the_lost_one_does_not_stop_the_retry(
    editor, parses, retry_waits
):
    """The pass shows ``low`` again too, whose own parse it did not make."""
    low, base = editor.folder / "low.ivy", editor.folder / "base.ivy"
    text = "#lang ivy1.7\ninclude base\n"
    low.write_text(text)
    base.write_text(BROKEN)
    indexer = editor.server.indexer
    read_file = indexer.reindex_own_file

    def read_then_lose(*args):
        result = read_file(*args)
        base.write_text(FINE)
        parses.to_lose = [text]
        return result

    async def live():
        pass_ended = asyncio.Event()
        await editor.reindex()
        await editor.open("m.ivy")
        await editor.open("low.ivy")
        low.write_text(FINE)
        await editor.reindex()
        indexer.reindex_own_file = read_then_lose
        retry_waits.acts.append(pass_ended.wait)
        others = asyncio.all_tasks()
        await editor.save_now("low.ivy")
        retry = editor.server.diagnostic_cache.list_retries[editor.uri("low.ivy")]
        await asyncio.wait(asyncio.all_tasks() - others - {retry})
        assert parses.to_lose == [] and editor.lists("low.ivy")[-1] != []
        pass_ended.set()
        await editor.settle()
        assert editor.lists("low.ivy")[-1] == editor.errors_now("low.ivy") == []

    asyncio.run(live())


def test_an_older_lost_list_does_not_take_the_newer_ones_number_away(
    editor, retry_waits, monkeypatch
):
    """Three lists of one text: the first and the last lose, the second is shown."""
    make, made, turns = compute.compute_diagnostics, [], itertools.count(1)

    async def live():
        loop = asyncio.get_running_loop()
        first_loses, second_is_ready, second_is_shown = (
            asyncio.Event() for _ in range(3)
        )
        until = {1: first_loses, 2: second_is_ready}

        def make_in_turn(*args, **kwargs):
            nth = next(turns)
            diagnostics = make(*args, **kwargs) if nth in (2, 4) else None
            made.append(nth)
            if nth in until:
                waiting = asyncio.wait_for(until[nth].wait(), WAIT)
                asyncio.run_coroutine_threadsafe(waiting, loop).result()
            if diagnostics is None:
                raise TimeoutError("busy")
            return diagnostics

        async def begin_a_list():
            count = len(made)
            task = asyncio.create_task(publisher.make_list_again(server, document))
            while len(made) == count:
                await asyncio.sleep(0)
            return task

        server = editor.server
        await editor.open("m.ivy", UNSAVED)
        document = server.workspace.get_text_document(editor.uri("m.ivy"))
        monkeypatch.setattr(publisher, "compute_diagnostics", make_in_turn)
        retry_waits.acts.extend([second_is_shown.wait, second_is_shown.wait])
        first, second = await begin_a_list(), await begin_a_list()
        (editor.folder / "low.ivy").write_text(FINE)
        await (await begin_a_list())
        first_loses.set()
        await first
        second_is_ready.set()
        await second
        assert editor.lists("m.ivy")[-1] != []
        second_is_shown.set()
        await editor.settle()
        assert editor.lists("m.ivy")[-1] == editor.errors_now("m.ivy") == []

    asyncio.run(live())


def test_a_close_ends_the_retry_of_a_lost_list(editor, parses):
    async def live():
        await editor.open("m.ivy")
        parses.to_lose = [UNSAVED]
        retries = editor.server.diagnostic_cache.list_retries
        await editor.edit_now("m.ivy", UNSAVED)
        while not retries:
            await asyncio.sleep(0.005)
        (retry,) = retries.values()
        await editor.close_now("m.ivy")
        await asyncio.wait({retry}, timeout=1)
        assert retry.cancelled()

    asyncio.run(live())


@pytest.mark.parametrize("listed", [True, False], ids=["had-a-list", "had-none"])
def test_a_verify_whose_own_list_loses_the_parser_lock_shows_what_ivy_said(
    listed, editor, parses, retry_waits
):
    """The retry then brings the list, beside what Ivy said."""
    _ivy_reports_an_error(editor)
    from_ivy, shown, pulled = (2, "of the old"), [], []

    async def wait_for_the_verify():
        await asyncio.wait({verify})
        shown.append(editor.lists("m.ivy")[-1])
        pulled.append(await editor.pull("m.ivy"))
        (editor.folder / "low.ivy").write_text(FINE)

    async def live():
        nonlocal verify
        if listed:
            await editor.open("m.ivy")
        else:
            editor.server.workspace.put_text_document(
                lsp.TextDocumentItem(editor.uri("m.ivy"), "ivy", 1, INCLUDES_LOW)
            )
        own = editor.errors_now("m.ivy") if listed else []
        parses.to_lose = [INCLUDES_LOW]
        retry_waits.acts.append(wait_for_the_verify)
        verify = asyncio.create_task(editor.verify_now("m.ivy"))
        reply = await verify
        assert (reply["success"], reply["diagnosticCount"]) == (False, 1)
        await editor.settle()
        assert parses.to_lose == []
        assert shown == pulled == [[*own, from_ivy]]
        assert editor.lists("m.ivy")[-1] == [from_ivy]

    verify = None
    asyncio.run(live())


@pytest.mark.parametrize("arrives", ["as-ivy-runs", "as-the-list-is-made"])
@pytest.mark.parametrize("lost", [True, False], ids=["list-lost", "list-made"])
def test_a_verify_shows_no_missing_include_that_was_found_meanwhile(
    lost, arrives, editor, hold_next_list, retry_waits
):
    """Ivy ran before ``low`` arrived, and says that it is missing."""
    _ivy_reports_an_error(editor, "module low.ivy not found")
    parser = editor.server.parser

    async def low_arrives():
        (editor.folder / "low.ivy").write_text(FINE)
        await _open_other(editor)
        assert editor.lists("m.ivy")[-1] == []

    def lose_the_next_parse(first=None):
        parse, loop = parser.parse, asyncio.get_running_loop()

        def lose(_source, _filename):
            parser.parse = parse
            if first is not None:
                asyncio.run_coroutine_threadsafe(first(), loop).result()
            raise TimeoutError("busy")

        parser.parse = lose

    async def while_ivy_runs():
        if arrives == "as-ivy-runs":
            await low_arrives()
            if lost:
                lose_the_next_parse()
        elif lost:
            lose_the_next_parse(low_arrives)
        else:
            hold_next_list("m.ivy", low_arrives)

    async def live():
        (editor.folder / "low.ivy").unlink()
        await editor.reindex()
        await editor.open("m.ivy")
        assert editor.lists("m.ivy")[-1] == [(2, "Unresolved include: low")]
        await editor.verify("m.ivy", while_ivy_runs)
        assert retry_waits.waits == ([5.0] if lost else [])
        assert editor.lists("m.ivy")[-1] == editor.errors_now("m.ivy") == []
        assert await editor.pull("m.ivy") == []

    asyncio.run(live())


@pytest.mark.parametrize("lost", [True, False], ids=["list-lost", "list-made"])
@pytest.mark.parametrize("opened", [True, False], ids=["just-opened", "not-open"])
def test_a_verify_begun_before_any_list_shows_no_include_that_was_found_meanwhile(
    opened, lost, editor, parses, retry_waits
):
    """No list tells that ``low`` was missing as Ivy began."""
    _ivy_reports_an_error(editor, "module low.ivy not found")
    low, stored = editor.folder / "low.ivy", editor.server.diagnostic_cache

    async def low_arrives():
        assert stored.get(editor.uri("m.ivy")) is None
        while opened and not editor.lists("m.ivy"):
            await asyncio.sleep(0)
        low.write_text(FINE)
        await _open_other(editor)
        if lost:
            parses.to_lose = [INCLUDES_LOW]

    async def live():
        low.unlink()
        await editor.reindex()
        opening = asyncio.create_task(editor.open_now("m.ivy")) if opened else None
        await asyncio.sleep(0)
        await editor.verify("m.ivy", low_arrives)
        if opening is not None:
            await opening
            assert editor.lists("m.ivy")[0] == [(2, "Unresolved include: low")]
        assert (parses.to_lose, len(retry_waits.waits)) == ([], int(opened and lost))
        assert editor.lists("m.ivy")[-1] == editor.errors_now("m.ivy") == []
        assert await editor.pull("m.ivy") == []

    asyncio.run(live())


@pytest.mark.parametrize("lost", [True, False], ids=["list-lost", "list-made"])
def test_a_verify_shows_no_missing_include_that_arrived_since_the_last_look(
    lost, editor, parses, retry_waits
):
    """Ivy's folder has the links of that look, so Ivy does not find ``low``."""
    _ivy_reports_an_error(editor, "module low.ivy not found")

    async def live():
        (editor.folder / "low.ivy").unlink()
        await editor.reindex()
        await editor.open("m.ivy")
        assert editor.lists("m.ivy")[-1] == [(2, "Unresolved include: low")]
        (editor.folder / "low.ivy").write_text(FINE)
        if lost:
            parses.to_lose = [INCLUDES_LOW]
        await editor.verify("m.ivy")
        await _open_other(editor)
        assert (parses.to_lose, len(retry_waits.waits)) == ([], int(lost))
        assert editor.lists("m.ivy")[-1] == editor.errors_now("m.ivy") == []
        assert await editor.pull("m.ivy") == []

    asyncio.run(live())


@pytest.mark.parametrize("before", ["no-list", "older-texts-list", "open-and-closed"])
def test_a_verify_of_an_unopened_file_that_loses_its_list_stores_none(
    before, editor, parses, retry_waits
):
    """No retry follows for such a file, so a later pull makes its list."""
    _ivy_reports_an_error(editor)

    async def live():
        if before == "open-and-closed":
            await editor.open("m.ivy")
            await editor.close("m.ivy")
            assert editor.lists("m.ivy")[-1] == []
        if before == "older-texts-list":
            (editor.folder / "m.ivy").write_text(UNSAVED)
            assert await editor.pull("m.ivy") != []
            (editor.folder / "m.ivy").write_text(INCLUDES_LOW)
        parses.to_lose = [INCLUDES_LOW]
        reply = await editor.verify_now("m.ivy")
        await editor.settle()
        assert (reply["success"], reply["diagnosticCount"]) == (False, 1)
        assert (parses.to_lose, retry_waits.waits) == ([], [])
        assert editor.lists("m.ivy")[-1] == [(2, "of the old")]
        assert await editor.pull("m.ivy") == editor.errors_now("m.ivy") != []

    asyncio.run(live())


#: What Ivy says of ``low`` on its line 3, and what is then shown on ``low``.
SAID_OF_LOW = {
    "says-nothing": (None, [(3, "syntax error (unexpected token '=')")]),
    "says-the-same": (
        "token '=': syntax error",
        [(3, "syntax error (unexpected token '=')")],
    ),
    "says-more": (
        "of the old",
        [(3, "syntax error (unexpected token '=')"), (3, "of the old")],
    ),
}


@pytest.mark.parametrize("says, shown", SAID_OF_LOW.values(), ids=SAID_OF_LOW.keys())
def test_a_verify_that_loses_its_list_keeps_what_open_documents_report_in_the_file(
    says, shown, editor, parses, retry_waits
):
    """``m`` is open and reports the error of ``low``, which is not open."""
    if says is not None:
        said = [f"low.ivy: line 3: error: {says}"]
        editor.ivy.reply = replace(editor.ivy.reply, ok=False, output_lines=said)

    async def live():
        await editor.open("m.ivy")
        assert editor.shown_on("low.ivy") == {editor.uri("low.ivy"): shown[:1]}
        parses.to_lose = [BROKEN]
        await editor.verify("low.ivy")
        assert (parses.to_lose, retry_waits.waits) == ([], [])
        assert editor.shown_on("low.ivy") == {editor.uri("low.ivy"): shown}
        await editor.close("m.ivy")
        assert editor.shown_on("low.ivy") == {}

    asyncio.run(live())


def test_a_verify_at_another_address_pushes_no_reported_error_there(
    editor, parses, retry_waits
):
    """The error stands at one address, where the end of the report clears it."""
    folder, link = editor.folder, editor.folder.with_name("link")
    link.symlink_to(folder)

    async def live():
        await editor.open("m.ivy")
        shown = editor.shown_on("low.ivy")
        assert list(shown) == [editor.uri("low.ivy")]
        parses.to_lose = [BROKEN]
        editor.folder = link
        await editor.verify("low.ivy")
        assert (parses.to_lose, editor.lists("low.ivy")) == ([], [[]])
        assert editor.shown_on("low.ivy") == shown

    asyncio.run(live())


def test_a_save_drops_what_ivy_said_of_the_file_below_an_unsaved_text(
    editor, parses, retry_waits
):
    """It stays so when the verify's own list loses the parser lock."""
    _ivy_reports_an_error(editor)

    async def live():
        await editor.open("m.ivy", UNSAVED)
        parses.to_lose = [UNSAVED]
        await editor.verify("m.ivy")
        assert (parses.to_lose, retry_waits.waits) == ([], [5.0])
        assert (2, "of the old") in editor.lists("m.ivy")[-1]
        await editor.save("m.ivy")
        assert editor.lists("m.ivy")[-1] == editor.errors_now("m.ivy") != []

    asyncio.run(live())


def test_a_retry_that_fails_for_another_reason_is_logged_and_ends(
    editor, retry_waits, monkeypatch, caplog
):
    errors = [TimeoutError("busy"), ValueError("no list")]
    make = compute.compute_diagnostics

    def fail(*args, **kwargs):
        if errors:
            raise errors.pop(0)
        return make(*args, **kwargs)

    async def live():
        await editor.open("m.ivy")
        monkeypatch.setattr(publisher, "compute_diagnostics", fail)
        await editor.refresh()

    asyncio.run(live())
    assert (errors, retry_waits.waits) == ([], [5.0])
    said = [r for r in caplog.records if r.message.startswith("Republishing")]
    assert [r.exc_info[0] for r in said] == [ValueError]


def test_the_lists_are_right_when_a_removed_files_pass_loses_the_parser_lock(
    editor, retry_waits
):
    """``m`` includes ``low`` by ``mid``, and both documents hold their file's text."""
    (editor.folder / "mid.ivy").write_text(INCLUDES_LOW)
    (editor.folder / "m.ivy").write_text("#lang ivy1.7\ninclude mid\n")

    def lose_the_lock(*_args):
        raise TimeoutError("busy")

    async def live():
        await editor.reindex()
        await editor.open("m.ivy")
        await editor.open("mid.ivy")
        assert editor.shown_on("low.ivy") != {}
        editor.server.indexer.reindex_named = lose_the_lock
        (editor.folder / "low.ivy").unlink()
        await _open_other(editor)
        assert editor.shown_on("low.ivy") == {}
        for name in ("m.ivy", "mid.ivy"):
            assert editor.lists(name)[-1] == editor.errors_now(name) != []

    asyncio.run(live())


def test_the_includers_of_a_removed_file_are_read_again_once_the_lock_is_free(
    editor, retry_waits
):
    """An open of the unchanged ``m`` takes its list from the parse in the index."""
    indexer = editor.server.indexer
    read_files = indexer.reindex_named

    def lose_the_lock(*_args):
        indexer.reindex_named = read_files
        raise TimeoutError("busy")

    async def live():
        await editor.reindex()
        await editor.open("m.ivy")
        indexer.reindex_named = lose_the_lock
        (editor.folder / "low.ivy").unlink()
        await _open_other(editor)
        await editor.settle()
        await editor.close("m.ivy")
        await editor.open("m.ivy")
        assert editor.lists("m.ivy")[-1] == editor.errors_now("m.ivy") != []
        assert editor.shown_on("low.ivy") == {}
        assert retry_waits.waits == [5.0]

    asyncio.run(live())


def test_the_retry_for_a_removed_file_reaches_the_includers_of_what_it_read(
    editor, retry_waits
):
    """``mid`` is mended outside while the retry waits, and includes ``low`` no more."""
    mid, indexer = editor.folder / "mid.ivy", editor.server.indexer
    mid.write_text(INCLUDES_LOW)
    read_files = indexer.reindex_named

    def lose_the_lock(*_args):
        indexer.reindex_named = read_files
        raise TimeoutError("busy")

    async def mend_mid():
        while editor.lists("m.ivy")[-1] != editor.errors_now("m.ivy"):
            await asyncio.sleep(0)
        mid.write_text(FINE)

    async def live():
        await editor.reindex()
        await editor.open("m.ivy", "#lang ivy1.7\ninclude mid\n")
        indexer.reindex_named = lose_the_lock
        retry_waits.acts.append(mend_mid)
        (editor.folder / "low.ivy").unlink()
        await _open_other(editor)
        await editor.settle()
        assert retry_waits.waits == [5.0]
        assert editor.lists("m.ivy")[-1] == editor.errors_now("m.ivy") == []

    asyncio.run(live())


async def _refresh_as_low_goes(editor):
    """Refresh ``m``; ``low`` goes after the check of its includes, before its parse."""
    parser, parse = editor.server.parser, editor.server.parser.parse

    def parse_without_low(source, filename):
        if os.path.basename(filename) == "m.ivy":
            parser.parse = parse
            (editor.folder / "low.ivy").unlink()
        return parse(source, filename)

    parser.parse = parse_without_low
    await editor.refresh_now()


#: What makes a list of the saved ``m`` while ``low`` is there, and the list. Only the
#: save has the index read ``m`` again.
WHILE_LOW_IS_BACK = {
    "saved": (lambda editor: editor.save_now("m.ivy"), []),
    "refreshed": (lambda editor: editor.refresh_now(), []),
    "refreshed-as-low-goes": (
        _refresh_as_low_goes,
        [(2, "module low.ivy not found")],
    ),
}


@pytest.mark.parametrize(
    "make, made", WHILE_LOW_IS_BACK.values(), ids=WHILE_LOW_IS_BACK.keys()
)
def test_the_lists_are_right_when_a_file_is_gone_before_its_arrival_is_followed(
    make, made, editor
):
    """``low`` comes and goes while the arrival of ``a`` keeps its own waiting."""
    folder, indexer = editor.folder, editor.server.indexer
    low = folder / "low.ivy"
    low.unlink()
    read_file, read_files = indexer.reindex_own_file, indexer.reindex_named
    a_is_read, a_goes_on, low_goes, low_goes_on = (threading.Event() for _ in range(4))
    looked_at = []

    def read_in_turn(path, generation):
        if path.endswith("/a.ivy"):
            a_is_read.set()
            assert a_goes_on.wait(WAIT)
        return read_file(path, generation)

    def hold_the_removals_pass(path, names, generation):
        if looked_at and path == str(low):
            low_goes.set()
            assert low_goes_on.wait(WAIT)
        return read_files(path, names, generation)

    async def open_new(name, *arriving):
        for each in (name, *arriving):
            (folder / each).write_text(FINE)
        await editor.open_now(name)

    async def live():
        await editor.reindex()
        await editor.open("m.ivy")
        indexer.reindex_own_file = read_in_turn
        indexer.reindex_named = hold_the_removals_pass
        await open_new("n.ivy", "a.ivy", "low.ivy")
        (arrivals,) = _follow_ups()
        assert await asyncio.to_thread(a_is_read.wait, WAIT)
        await make(editor)
        assert editor.lists("m.ivy")[-1] == made
        looked_at.append(low)
        low.unlink(missing_ok=True)
        await open_new("o.ivy")
        assert await asyncio.to_thread(low_goes.wait, WAIT)
        a_goes_on.set()
        await asyncio.wait({arrivals}, timeout=0.5)
        low_goes_on.set()
        await editor.settle()
        assert editor.lists("m.ivy")[-1] == editor.errors_now("m.ivy") != []
        in_the_index = indexer.indexed_parse(str(folder / "m.ivy"), INCLUDES_LOW)
        assert not in_the_index.success

    asyncio.run(live())


def _follow_ups():
    """The running tasks that follow a change of the folders."""
    return [
        task
        for task in asyncio.all_tasks()
        if task.get_coro().__qualname__.endswith("_follow_disk")
    ]


@pytest.mark.parametrize("gone", [True, False], ids=["one-goes", "none-goes"])
def test_files_that_arrive_together_cost_an_unsaved_text_one_parse(
    gone, editor, parses
):
    arriving = ["a", "b", "c"]
    unsaved = "#lang ivy1.7\n" + "".join(
        f"include {name}\n" for name in [*arriving, "low"]
    )

    async def live():
        await editor.open("m.ivy", unsaved)
        assert editor.lists("m.ivy")[-1] != []
        for name in arriving:
            (editor.folder / f"{name}.ivy").write_text(FINE)
        if gone:
            (editor.folder / "low.ivy").unlink()
        parses.texts.clear()
        await _open_other(editor)
        assert parses.texts.count(unsaved) == 1
        assert editor.lists("m.ivy")[-1] == editor.errors_now("m.ivy") != []

    asyncio.run(live())


def test_an_unsaved_text_sees_which_of_several_files_is_gone(editor):
    """One pass serves them all. Each text includes one file, whichever goes first."""
    texts = {f"{name}.ivy": f"#lang ivy1.7\ninclude {name}low\n" for name in "mk"}
    (editor.folder / "k.ivy").write_text(FINE)

    async def live():
        for name in "mk":
            (editor.folder / f"{name}low.ivy").write_text(FINE)
        await editor.reindex()
        for name, text in texts.items():
            await editor.open(name, text)
            assert editor.lists(name)[-1] == []
        for name in "mk":
            (editor.folder / f"{name}low.ivy").unlink()
        await _open_other(editor)
        for name in texts:
            assert editor.lists(name)[-1] == editor.errors_now(name) != []

    asyncio.run(live())


def test_an_unsaved_text_sees_the_new_file_that_the_editor_opens(editor):
    low = editor.folder / "low.ivy"
    low.unlink()

    async def live():
        await editor.reindex()
        await editor.open("m.ivy", UNSAVED)
        assert editor.lists("m.ivy")[-1] != []
        low.write_text(FINE)
        await editor.open("low.ivy")
        assert editor.lists("m.ivy")[-1] == []

    asyncio.run(live())


def test_a_document_closed_while_another_is_parsed_costs_no_parse(
    editor, parses, hold_next_list
):
    other = INCLUDES_LOW + "type v\n"
    (editor.folder / "k.ivy").write_text(INCLUDES_LOW)

    async def live():
        await editor.reindex()
        await editor.open("m.ivy", UNSAVED)
        await editor.open("k.ivy", other)
        await editor.open("low.ivy")
        await editor.edit("low.ivy", FINE)
        parses.texts.clear()
        hold_next_list("m.ivy", lambda: editor.close_now("k.ivy"))
        await editor.save("low.ivy")
        assert UNSAVED in parses.texts
        assert other not in parses.texts

    asyncio.run(live())


def test_a_retry_reaches_the_includers_of_every_file_that_it_read(editor, retry_waits):
    """``mid`` was mended outside, and includes ``low`` no more when it is read."""
    mid = editor.folder / "mid.ivy"
    mid.write_text(INCLUDES_LOW + "relation = q\n")
    (editor.folder / "low.ivy").write_text(FINE)
    indexer = editor.server.indexer
    read_file = indexer.reindex_own_file

    def lose_the_lock(*_args):
        indexer.reindex_own_file = read_file
        raise TimeoutError("busy")

    async def live():
        await editor.reindex()
        await editor.open("m.ivy", "#lang ivy1.7\ninclude mid\n")
        assert editor.lists("m.ivy")[-1] != []
        await editor.open("low.ivy")
        mid.write_text(FINE)
        indexer.reindex_own_file = lose_the_lock
        await editor.save("low.ivy")
        assert retry_waits.waits == [5.0]
        assert editor.lists("m.ivy")[-1] == []

    asyncio.run(live())


def test_a_file_that_arrives_and_is_not_text_is_not_analysed(editor):
    analysed = []

    def analyze(_source, filepath, _trigger, parse_result=None):
        analysed.append(os.path.basename(filepath))
        return parse_result

    async def live():
        editor.server.analysis_pipeline = SimpleNamespace(
            analyze=analyze, is_file_analyzed=lambda _path: True
        )
        (editor.folder / "text.ivy").write_text(FINE)
        (editor.folder / "other.ivy").write_bytes(b"#lang ivy1.7\n# caf\xe9\n")
        await _open_other(editor)
        assert sorted(analysed) == ["n.ivy", "text.ivy"]

    asyncio.run(live())


#: An event of ``m`` before which the server looks at the folders, and what comes first.
LOOKS = {
    "open": (lambda editor: editor.open("m.ivy"), []),
    "unchanged-open": (lambda editor: editor.open("m.ivy"), ["open", "close"]),
    "save": (lambda editor: editor.save("m.ivy"), ["open"]),
}


@pytest.mark.parametrize("change", ["closed", "edited", "opened-again"])
@pytest.mark.parametrize("event, before", LOOKS.values(), ids=LOOKS.keys())
def test_a_text_that_is_gone_after_the_look_at_the_folders_gets_no_list(
    event, before, change, editor
):
    resolver = editor.server.indexer.resolver
    look, looks = resolver.refresh_if_moved, []

    async def live():
        loop = asyncio.get_running_loop()

        async def change_m():
            if change == "edited":
                await _to_its_end(editor.edit_now("m.ivy", FINE))
                return
            await editor.close_now("m.ivy")
            if change == "opened-again":
                await _to_its_end(editor.open_now("m.ivy", FINE))

        def change_then_look():
            resolver.refresh_if_moved = look
            looks.append(asyncio.run_coroutine_threadsafe(change_m(), loop).result())
            return look()

        for each in before:
            await getattr(editor, each)("m.ivy")
        (editor.folder / "n.ivy").write_text(FINE)
        resolver.refresh_if_moved = change_then_look
        await event(editor)
        assert len(looks) == 1
        assert editor.lists("m.ivy")[-1] == []
        assert editor.shown_on("low.ivy") == {}
        assert editor.is_open("m.ivy") == (change != "closed")

    asyncio.run(live())


def _ivy_reports_an_error(editor, says="of the old"):
    editor.ivy.reply = replace(
        editor.ivy.reply, ok=False, output_lines=[f"m.ivy: line 2: error: {says}"]
    )


@pytest.mark.parametrize("says", ["nothing", "an-error"])
@pytest.mark.parametrize("wait", [False, True], ids=["open-runs-on", "open-has-ended"])
def test_a_verify_shows_nothing_on_a_text_that_was_opened_again(
    editor, hold_next_list, says, wait
):
    if says == "an-error":
        _ivy_reports_an_error(editor)

    async def open_again():
        await editor.close_now("m.ivy")
        opened = editor.open_now("m.ivy", FINE)
        await (_to_its_end(opened) if wait else opened)

    async def live():
        await editor.open("m.ivy")
        hold_next_list("m.ivy", open_again)
        await editor.verify("m.ivy")
        assert editor.lists("m.ivy")[-1] == editor.errors_now("m.ivy") == []
        assert await editor.pull("m.ivy") == []

    asyncio.run(live())


def test_a_saves_check_shows_nothing_on_a_text_opened_again_and_edited(
    editor, hold_next_list, monkeypatch
):
    monkeypatch.setattr(
        commands_helpers, "resolve_check_target", lambda server, path, text: path
    )
    _ivy_reports_an_error(editor)

    async def open_again():
        await editor.close_now("m.ivy")
        await editor.open_now("m.ivy")

    async def live():
        await editor.open("m.ivy")
        hold_next_list("m.ivy", open_again)
        editor.ivy.meanwhile = lambda: _to_its_end(editor.edit_now("m.ivy", FINE))
        await editor.save("m.ivy")
        assert editor.lists("m.ivy")[-1] == editor.errors_now("m.ivy") == []

    asyncio.run(live())


#: A request that looks at the folders before it begins, made of ``m``.
REQUESTS = {
    "verify": lambda editor: editor.verify("m.ivy"),
    "refresh": lambda editor: editor.refresh(),
}


@pytest.mark.parametrize("ask", REQUESTS.values(), ids=REQUESTS.keys())
def test_a_file_that_came_and_went_after_a_request_leaves_no_list_that_found_it(
    ask, editor
):
    """The request's look counts ``low`` among the files, so the next misses it."""
    low = editor.folder / "low.ivy"
    low.unlink()

    async def live():
        await editor.reindex()
        await editor.open("m.ivy")
        low.write_text(FINE)
        await ask(editor)
        assert editor.lists("m.ivy")[-1] == []
        low.unlink()
        await _open_other(editor)
        assert editor.lists("m.ivy")[-1] == editor.errors_now("m.ivy") != []
        assert await editor.pull("m.ivy") == editor.errors_now("m.ivy")

    asyncio.run(live())


def test_a_file_that_came_as_ivy_ran_and_went_leaves_no_list_that_found_it(editor):
    low = editor.folder / "low.ivy"
    low.unlink()

    async def low_comes():
        low.write_text(FINE)

    async def live():
        await editor.reindex()
        await editor.open("m.ivy")
        await editor.verify("m.ivy", low_comes)
        assert editor.lists("m.ivy")[-1] == []
        low.unlink()
        await _open_other(editor)
        assert editor.lists("m.ivy")[-1] == editor.errors_now("m.ivy") != []

    asyncio.run(live())


async def _compile_t(editor):
    """Compile the test entry point ``t_test``."""
    document = {"uri": editor.uri("m_tests/t_test.ivy")}
    params = {"textDocument": document, "workDoneToken": None}
    reply = await editor._handlers["ivy/compile"](namedtuple_params(params))
    assert reply["success"], reply["message"]
    await editor.settle()


@pytest.mark.parametrize(
    "ask",
    [
        lambda editor: editor.verify("m_tests/t_test.ivy"),
        REQUESTS["refresh"],
        _compile_t,
    ],
    ids=["verify", "refresh", "compile"],
)
def test_a_file_that_a_requests_look_finds_is_indexed_as_an_arrival(ask, editor):
    """The next look finds it no more, so nothing else would index it."""
    low = editor.folder / "low.ivy"
    low.unlink()
    (editor.folder / "m_tests").mkdir()
    test = FINE + "action f\nexport f\n"
    (editor.folder / "m_tests" / "t_test.ivy").write_text(test)

    async def live():
        await editor.reindex()
        await editor.open("m.ivy")
        low.write_text(FINE)
        await ask(editor)
        await _open_other(editor)
        assert editor.lists("m.ivy")[-1] == editor.errors_now("m.ivy") == []
        assert editor.server.indexer.indexed_parse(str(low), FINE) is not None

    asyncio.run(live())


def test_a_file_that_an_overtaken_edits_look_finds_is_indexed_as_an_arrival(editor):
    """The next edit ends the work of the first while its look runs."""
    low, resolver = editor.folder / "low.ivy", editor.server.indexer.resolver
    low.unlink()
    look, looks = resolver.refresh_if_moved, []

    async def live():
        loop = asyncio.get_running_loop()

        def look_as_the_next_edit_comes():
            resolver.refresh_if_moved = look
            looks.append(look())
            edited = editor.edit_now("m.ivy", UNSAVED + "type v\n")
            asyncio.run_coroutine_threadsafe(edited, loop).result()
            return looks[-1]

        await editor.reindex()
        await editor.open("m.ivy")
        low.write_text(FINE)
        resolver.refresh_if_moved = look_as_the_next_edit_comes
        await editor.edit("m.ivy", UNSAVED)
        assert [refresh.added for refresh in looks] == [{str(low)}]
        assert editor.server.indexer.indexed_parse(str(low), FINE) is not None

    asyncio.run(live())


def test_a_verify_runs_ivy_where_a_file_that_arrived_since_the_last_look_is_linked(
    editor,
):
    """Ivy says what it finds in the folder that it runs in, at each of two verifies."""
    staged = os.path.join(editor.server.indexer.resolver.staging_dir, "low.ivy")
    found = []

    async def ivy_looks_for_low():
        found.append(os.path.exists(staged))
        if not found[-1]:
            _ivy_reports_an_error(editor, "module low.ivy not found")

    async def live():
        (editor.folder / "low.ivy").unlink()
        await editor.reindex()
        await editor.open("m.ivy")
        (editor.folder / "low.ivy").write_text(FINE)
        for _ in range(2):
            await editor.verify("m.ivy", ivy_looks_for_low)
            assert editor.lists("m.ivy")[-1] == []
        assert found == [True, True]

    asyncio.run(live())


def test_a_verify_checks_no_test_that_went_since_the_last_look(editor):
    """``t`` includes ``m``, so a check of ``m`` is one of ``t`` while it is there."""
    test = editor.folder / "t.ivy"
    test.write_text("#lang ivy1.7\ninclude m\naction f\nexport f\n")

    async def live():
        await editor.reindex()
        await editor.verify("m.ivy")
        test.unlink()
        await editor.verify("m.ivy")
        assert [call.argv[-1] for call in editor.ivy.calls] == ["t.ivy", "m.ivy"]

    asyncio.run(live())


@pytest.mark.parametrize("seen", [False, True], ids=["unseen", "each-step-seen"])
def test_a_verify_shows_no_missing_include_that_went_and_returned_as_ivy_ran(
    seen, editor
):
    _ivy_reports_an_error(editor, "module low.ivy not found")
    low = editor.folder / "low.ivy"
    low.write_text(FINE)

    async def look(name):
        if seen:
            (editor.folder / name).write_text(FINE)
            await _to_its_end(editor.open_now(name))

    async def goes_and_returns():
        low.unlink()
        await look("n.ivy")
        low.write_text(FINE)
        await look("o.ivy")

    async def live():
        await editor.reindex()
        await editor.open("m.ivy")
        await editor.verify("m.ivy", goes_and_returns)
        assert editor.lists("m.ivy")[-1] == editor.errors_now("m.ivy") == []
        assert await editor.pull("m.ivy") == []

    asyncio.run(live())


def test_a_verify_shows_an_include_that_ivy_alone_misses(editor):
    """Nothing moved as Ivy ran: it ran where the server's own links stand."""
    _ivy_reports_an_error(editor, "module low.ivy not found")
    (editor.folder / "low.ivy").write_text(FINE)

    async def live():
        await editor.reindex()
        await editor.open("m.ivy")
        await editor.verify("m.ivy")
        assert editor.lists("m.ivy")[-1] == [(2, "module low.ivy not found")]

    asyncio.run(live())


@pytest.mark.parametrize("built", ["as-ivy-runs", "after-the-verify", "never"])
def test_a_verify_before_the_index_is_built_leaves_no_missing_include_that_is_found(
    built, editor
):
    """Ivy ran in the file's own folder, where no other folder's file is linked.

    When set-up has ended without an index, Ivy alone tells of a missing include.
    """
    _ivy_reports_an_error(editor, "module low.ivy not found")
    (editor.folder / "low.ivy").write_text(FINE)
    server = editor.server
    index = server.indexer, server.parser

    async def set_up_ends():
        server.initializing = False
        if built != "never":
            server.indexer, server.parser = index

    async def live():
        await editor.reindex()
        server.indexer = server.parser = None
        server.initializing = True
        await editor.open("m.ivy")
        if built == "never":
            await set_up_ends()
        await editor.verify("m.ivy", set_up_ends if built == "as-ivy-runs" else None)
        await set_up_ends()
        await editor.refresh()
        shown = [(2, "module low.ivy not found")] if built == "never" else []
        assert editor.lists("m.ivy")[-1] == await editor.pull("m.ivy") == shown

    asyncio.run(live())
    server.indexer = index[0]  # The editor's end removes its staging folder.


@pytest.mark.parametrize("returns", ["before-the-retry", "as-its-pass-runs"])
def test_the_includers_of_every_file_that_went_are_read_when_the_first_is_back(
    returns, editor, retry_waits
):
    """One pass serves ``klow`` and ``mlow``, under the name of ``klow``."""
    folder, indexer = editor.folder, editor.server.indexer
    for name in "mk":
        (folder / f"{name}.ivy").write_text(f"#lang ivy1.7\ninclude {name}low\n")
        (folder / f"{name}low.ivy").write_text(FINE)
    read_files = indexer.reindex_named

    async def klow_returns():
        (folder / "klow.ivy").write_text(FINE)
        await editor.open_now("klow.ivy")

    def lose_the_lock(*_args):
        indexer.reindex_named = read_files
        raise TimeoutError("busy")

    async def until_klow_is_back(path, generation):
        # The open waits for the pass before it reads the file again.
        opening = asyncio.create_task(klow_returns())
        while indexer.is_current_generation(path, generation):
            await asyncio.sleep(0)
        return opening

    async def live():
        loop = asyncio.get_running_loop()

        def read_as_klow_returns(path, named, generation):
            indexer.reindex_named = read_files
            back = until_klow_is_back(path, generation)
            asyncio.run_coroutine_threadsafe(back, loop).result()
            return read_files(path, named, generation)

        await editor.reindex()
        await editor.open("m.ivy")
        for name in "mk":
            (folder / f"{name}low.ivy").unlink()
        if returns == "before-the-retry":
            indexer.reindex_named = lose_the_lock
            retry_waits.acts.append(klow_returns)
        else:
            indexer.reindex_named = read_as_klow_returns
        await _open_other(editor)
        await editor.settle()
        assert len(retry_waits.waits) == int(returns == "before-the-retry")
        for name in "mk":
            text = (folder / f"{name}.ivy").read_text()
            in_the_index = indexer.indexed_parse(str(folder / f"{name}.ivy"), text)
            assert in_the_index.success == (name == "k")
        # An open of the unchanged file takes its list from the index's parse.
        await editor.close("m.ivy")
        await editor.open("m.ivy")
        assert editor.lists("m.ivy")[-1] == editor.errors_now("m.ivy") != []

    asyncio.run(live())


@pytest.mark.parametrize(
    "text",
    [BROKEN, BROKEN.replace("relation r\n", "relation r\nrelation s\n")],
    ids=["same", "changed"],
)
def test_an_included_files_error_is_shown_again_when_the_file_went_and_returned(
    text, editor
):
    """``m`` is read when ``low`` is back, so its list may report what it did before."""
    low, indexer = editor.folder / "low.ivy", editor.server.indexer
    read_files = indexer.reindex_named

    def read_when_low_is_back(*args):
        indexer.reindex_named = read_files
        low.write_text(text)
        return read_files(*args)

    async def live():
        await editor.open("m.ivy")
        shown = editor.shown_on("low.ivy")
        assert shown != {}
        indexer.reindex_named = read_when_low_is_back
        low.unlink()
        await _open_other(editor)
        assert indexer.reindex_named == read_files
        cleared, *again = editor.lists("low.ivy")[1:]
        assert (cleared, len(again)) == ([], 1)
        assert (editor.shown_on("low.ivy") == shown) == (text == BROKEN)

    asyncio.run(live())


@pytest.mark.parametrize("ask", ["verify", "refresh"])
def test_a_document_closed_during_a_requests_look_gets_no_list(ask, editor):
    resolver = editor.server.indexer.resolver
    look = resolver.refresh_if_moved

    async def live():
        loop = asyncio.get_running_loop()

        def look_as_m_closes():
            resolver.refresh_if_moved = look
            closed = editor.close_now("m.ivy")
            asyncio.run_coroutine_threadsafe(closed, loop).result()
            return look()

        await editor.open("m.ivy")
        resolver.refresh_if_moved = look_as_m_closes
        await REQUESTS[ask](editor)
        assert not editor.is_open("m.ivy")
        assert editor.lists("m.ivy")[-1] == []
        assert editor.shown_on("low.ivy") == {}

    asyncio.run(live())


@pytest.mark.parametrize("built", ["as-the-list-is-made", "after-the-verify", "never"])
@pytest.mark.parametrize("opened", [True, False], ids=["open", "not-open"])
def test_a_verify_before_the_index_is_built_shows_an_include_that_is_missing(
    opened, built, editor, monkeypatch
):
    """No list of the server's own says so while there is no index."""
    _ivy_reports_an_error(editor, "module low.ivy not found")
    (editor.folder / "low.ivy").unlink()
    server, make = editor.server, compute.compute_diagnostics
    index = server.indexer, server.parser
    from_ivy, own = "module low.ivy not found", "Unresolved include: low"

    def set_up_ends():
        server.initializing = False
        if built != "never":
            server.indexer, server.parser = index

    def make_as_set_up_ends(*args):
        made = make(*args)
        set_up_ends()
        return made

    async def live():
        await editor.reindex()
        server.indexer = server.parser = None
        server.initializing = True
        if opened:
            await editor.open("m.ivy")
        at_once = built == "as-the-list-is-made"
        if at_once:
            monkeypatch.setattr(compute, "compute_diagnostics", make_as_set_up_ends)
        await editor.verify("m.ivy")
        shown = [(2, own if at_once else from_ivy)]
        assert editor.lists("m.ivy")[-1] == await editor.pull("m.ivy") == shown
        if opened:
            await editor.save("m.ivy")
        assert editor.lists("m.ivy")[-1] == shown
        set_up_ends()
        if opened:
            await editor.save("m.ivy")
        if opened and built != "never":
            shown = [(2, own)]
        assert editor.lists("m.ivy")[-1] == await editor.pull("m.ivy") == shown

    try:
        asyncio.run(live())
    finally:
        server.indexer = index[0]  # The editor's end removes its staging folder.


@pytest.mark.parametrize("missing", [False, True], ids=["found", "missing"])
def test_what_a_saves_check_misses_before_the_index_is_built_ends_when_it_is_found(
    missing, editor
):
    _ivy_reports_an_error(editor, "module low.ivy not found")
    (editor.folder / "low.ivy").write_text(FINE)
    (editor.folder / "m.ivy").write_text(INCLUDES_LOW + "action f\nexport f\n")
    server = editor.server
    index = server.indexer, server.parser

    async def live():
        if missing:
            (editor.folder / "low.ivy").unlink()
        await editor.reindex()
        server.indexer = server.parser = None
        server.initializing = True
        await editor.open("m.ivy")
        await editor.save("m.ivy")
        await editor.refresh()
        assert editor.lists("m.ivy")[-1] == [(2, "module low.ivy not found")]
        server.indexer, server.parser = index
        server.initializing = False
        await editor.refresh()
        shown = [(2, "Unresolved include: low")] if missing else []
        assert editor.lists("m.ivy")[-1] == await editor.pull("m.ivy") == shown

    try:
        asyncio.run(live())
    finally:
        server.indexer = index[0]  # The editor's end removes its staging folder.


@pytest.mark.parametrize("missing", [False, True], ids=["found", "missing"])
def test_a_saves_check_that_outlasts_the_set_up_shows_an_include_only_if_it_is_missing(
    missing, editor
):
    """Ivy began when there was no index, so its word is judged when it has ended."""
    _ivy_reports_an_error(editor, "module low.ivy not found")
    (editor.folder / "low.ivy").write_text(FINE)
    (editor.folder / "m.ivy").write_text(INCLUDES_LOW + "action f\nexport f\n")
    server = editor.server
    index = server.indexer, server.parser

    async def set_up_ends():
        server.indexer, server.parser = index
        server.initializing = False

    async def live():
        if missing:
            (editor.folder / "low.ivy").unlink()
        await editor.reindex()
        server.indexer = server.parser = None
        server.initializing = True
        await editor.open("m.ivy")
        editor.ivy.meanwhile = set_up_ends
        await editor.save("m.ivy")
        assert server.indexer is index[0]
        shown = [(2, "module low.ivy not found")] if missing else []
        assert editor.lists("m.ivy")[-1] == await editor.pull("m.ivy") == shown
        await editor.refresh()
        shown = [(2, "Unresolved include: low")] if missing else []
        assert editor.lists("m.ivy")[-1] == await editor.pull("m.ivy") == shown

    try:
        asyncio.run(live())
    finally:
        server.indexer = index[0]  # The editor's end removes its staging folder.


@pytest.mark.parametrize("moved", ["each-step-seen", "unseen", None])
def test_a_saves_check_shows_an_include_that_ivy_alone_misses_only_if_none_moved(
    moved, editor
):
    """``low`` goes and returns as Ivy runs. Other documents' looks see it, or none."""
    _ivy_reports_an_error(editor, "module low.ivy not found")
    low = editor.folder / "low.ivy"
    low.write_text(FINE)
    (editor.folder / "m.ivy").write_text(INCLUDES_LOW + "action f\nexport f\n")

    async def look(name):
        if moved != "unseen":
            (editor.folder / name).write_text(FINE)
            await _to_its_end(editor.open_now(name))

    async def goes_and_returns():
        low.unlink()
        await look("n.ivy")
        low.write_text(FINE)
        await look("o.ivy")

    async def live():
        await editor.reindex()
        await editor.open("m.ivy")
        editor.ivy.meanwhile = goes_and_returns if moved else None
        await editor.save("m.ivy")
        shown = [] if moved else [(2, "module low.ivy not found")]
        assert editor.lists("m.ivy")[-1] == await editor.pull("m.ivy") == shown

    asyncio.run(live())


def test_a_verify_misses_no_include_that_went_and_returned_as_its_list_was_made(
    editor, monkeypatch
):
    low, make = editor.folder / "low.ivy", compute.compute_diagnostics
    low.write_text(FINE)
    made = []

    def make_the_first_without_low(*args):
        if made:
            return make(*args)
        low.unlink()
        missing = make(*args)
        low.write_text(FINE)
        made.append(errors_of(missing))
        return missing

    async def live():
        await editor.reindex()
        await editor.open("m.ivy")
        monkeypatch.setattr(compute, "compute_diagnostics", make_the_first_without_low)
        await editor.verify("m.ivy")
        assert made == [[(2, "Unresolved include: low")]]
        assert editor.lists("m.ivy")[-1] == editor.errors_now("m.ivy") == []
        assert await editor.pull("m.ivy") == []

    asyncio.run(live())


@pytest.mark.parametrize("says", [None, "of the old"], ids=["ivy-ok", "ivy-error"])
@pytest.mark.parametrize(
    "listed_by", ["open", "pull", "pull-of-an-older-text", "nothing"]
)
def test_a_verify_that_loses_only_its_second_list_shows_the_first(
    listed_by, says, editor, hold_next_list, parses, retry_waits
):
    """A retry then makes an open document's list again; a pull makes the other's.

    What a pull has stored stays, and Ivy's errors go over it.
    """
    if says is not None:
        _ivy_reports_an_error(editor, says)
    text = INCLUDES_LOW + "relation = q\n"
    (editor.folder / "low.ivy").write_text(FINE)
    (editor.folder / "m.ivy").write_text(text)
    from_ivy = [] if says is None else [(2, says)]
    before_the_retry = []

    async def a_folder_changes():
        (editor.folder / "n.ivy").write_text(FINE)
        parses.to_lose = [text]

    async def wait_for_the_verify():
        await asyncio.wait({verify})
        before_the_retry.extend(editor.lists("m.ivy"))

    async def live():
        nonlocal verify
        await editor.reindex()
        if listed_by == "pull-of-an-older-text":
            (editor.folder / "m.ivy").write_text("relation = r\n" + text)
            assert len(await editor.pull("m.ivy")) == 1
            (editor.folder / "m.ivy").write_text(text)
        elif listed_by != "nothing":
            await getattr(editor, listed_by)("m.ivy")
        own = editor.errors_now("m.ivy")
        assert [line for line, _ in own] == [3]
        editor.pushed.clear()
        hold_next_list("m.ivy", a_folder_changes)
        retry_waits.acts.append(wait_for_the_verify)
        verify = asyncio.create_task(editor.verify_now("m.ivy"))
        await verify
        await editor.settle()
        shown = [*own, *from_ivy]
        assert parses.to_lose == []
        if listed_by == "open":
            assert retry_waits.waits == [5.0]
            assert before_the_retry == [shown]
            assert editor.lists("m.ivy") == [shown, shown]
            assert await editor.pull("m.ivy") == shown
        else:
            assert retry_waits.waits == []
            assert editor.lists("m.ivy") == [shown]
            stored = editor.server.diagnostic_cache.get(editor.uri("m.ivy"))
            assert (stored is None) == (listed_by != "pull")
            assert await editor.pull("m.ivy") == (own if stored is None else shown)

    verify = None
    asyncio.run(live())


def test_a_verify_that_loses_its_second_list_shows_no_first_one_that_is_older(
    editor, hold_next_list, parses, retry_waits
):
    """A list that found ``low`` was begun after the verify's first, and is shown."""
    low, before_the_retry = editor.folder / "low.ivy", []

    async def low_arrives_and_a_list_finds_it():
        low.write_text(FINE)
        await publisher.make_list_again(editor.server, document)
        assert editor.lists("m.ivy")[-1] == []
        parses.to_lose = [INCLUDES_LOW]

    async def wait_for_the_verify():
        await asyncio.wait({verify})
        before_the_retry.extend(editor.lists("m.ivy"))

    async def live():
        nonlocal document, verify
        low.unlink()
        await editor.reindex()
        await editor.open("m.ivy")
        assert editor.lists("m.ivy")[-1] == [(2, "Unresolved include: low")]
        document = editor.server.workspace.get_text_document(editor.uri("m.ivy"))
        hold_next_list("m.ivy", low_arrives_and_a_list_finds_it)
        retry_waits.acts.append(wait_for_the_verify)
        verify = asyncio.create_task(editor.verify_now("m.ivy"))
        await verify
        await editor.settle()
        assert (parses.to_lose, retry_waits.waits) == ([], [5.0])
        assert before_the_retry[-1] == editor.lists("m.ivy")[-1] == []

    document = verify = None
    asyncio.run(live())


@pytest.mark.parametrize("later_is", ["stored", "only-shown"])
def test_a_verify_of_a_closed_file_shows_no_first_list_older_than_a_later_verifys(
    later_is, editor, hold_next_list, parses
):
    """The later verify finds ``low``; then the first one loses its second list.

    The later one's list is only shown when that verify loses its own second list.
    """
    low = editor.folder / "low.ivy"
    # A parse of the index that lost the lock in a list's place would not count.
    lost = ["m.ivy"] if later_is == "stored" else ["m.ivy", "m.ivy"]

    async def a_folder_changes():
        (editor.folder / "n.ivy").write_text(FINE)
        await _to_its_end(editor.open_now("n.ivy"))
        parses.to_lose = [INCLUDES_LOW]

    async def low_arrives_and_another_verify_finds_it():
        low.write_text(FINE)
        # The index reads ``m`` again for it: that parse must lose no lock.
        await _to_its_end(editor.open_now("o.ivy"))
        if later_is == "only-shown":
            hold_next_list("m.ivy", a_folder_changes)
        await _to_its_end(editor.verify_now("m.ivy"))
        assert editor.lists("m.ivy")[-1] == []
        stored = editor.server.diagnostic_cache.get(editor.uri("m.ivy"))
        assert (stored is not None) == (later_is == "stored")
        parses.to_lose = [INCLUDES_LOW]

    async def live():
        (editor.folder / "o.ivy").write_text(FINE)
        low.unlink()
        await editor.reindex()
        hold_next_list("m.ivy", low_arrives_and_another_verify_finds_it)
        await editor.verify_now("m.ivy")
        await editor.settle()
        assert (parses.to_lose, hold_next_list.lost) == ([], lost)
        assert editor.lists("m.ivy")[-1] == await editor.pull("m.ivy") == []

    asyncio.run(live())


@pytest.mark.parametrize("low_comes", [True, False], ids=["low-comes", "low-is-there"])
def test_a_verify_overtaken_by_one_whose_list_is_only_shown_shows_no_older_one(
    low_comes, editor, hold_next_list, parses
):
    """The file is not open; the later verify ends in the older one's second list."""
    _ivy_reports_an_error(editor, "of Ivy's")
    low = editor.folder / "low.ivy"
    low.write_text(FINE)

    async def a_folder_changes(name):
        (editor.folder / name).write_text(FINE)
        await _to_its_end(editor.open_now(name))

    async def it_loses_its_second_list():
        await a_folder_changes("n.ivy")
        parses.to_lose = [INCLUDES_LOW]

    async def a_later_verify_ends():
        if low_comes:
            low.write_text(FINE)
            await a_folder_changes("o.ivy")
        hold_next_list("m.ivy", it_loses_its_second_list)
        await _to_its_end(editor.verify_now("m.ivy"))
        assert parses.to_lose == []
        assert editor.lists("m.ivy")[-1] == [(2, "of Ivy's")]

    async def the_first_list_is_made():
        await a_folder_changes("p.ivy")
        hold_next_list("m.ivy", a_later_verify_ends)

    async def live():
        if low_comes:
            low.unlink()
        await editor.reindex()
        hold_next_list("m.ivy", the_first_list_is_made)
        await editor.verify_now("m.ivy")
        await editor.settle()
        assert editor.lists("m.ivy")[-1] == [(2, "of Ivy's")]

    asyncio.run(live())


def test_a_compile_picks_no_test_that_went_since_the_last_look(editor):
    test = editor.folder / "m_tests" / "t_test.ivy"
    test.parent.mkdir()
    test.write_text("#lang ivy1.7\ninclude m\naction f\nexport f\n")
    document = {"uri": editor.uri("m.ivy")}
    params = {"textDocument": document, "workDoneToken": None}

    async def live():
        await editor.reindex()
        test.unlink()
        reply = await editor._handlers["ivy/compile"](namedtuple_params(params))
        await editor.settle()
        assert reply["message"].startswith("No test entry point encloses")
        assert editor.ivy.calls == []

    asyncio.run(live())


@pytest.mark.parametrize("first", ["document-event", "tool-call"])
def test_what_two_looks_find_is_followed_in_the_order_in_which_they_found_it(
    first, editor
):
    """One finds ``low`` gone; it is back, and the next look finds it added."""
    low, resolver = editor.folder / "low.ivy", editor.server.indexer.resolver
    low.write_text(FINE)
    look = resolver.refresh_if_moved
    looks = []

    def low_is_indexed():
        return editor.server.indexer.indexed_parse(str(low), FINE) is not None

    async def look_until_low_is_indexed():
        await editor.open_now("o.ivy")
        while not low_is_indexed():
            await asyncio.sleep(0.01)

    async def live():
        loop = asyncio.get_running_loop()

        def look_as_another_begins():
            resolver.refresh_if_moved = look
            found = look()
            low.write_text(FINE)
            (editor.folder / "o.ivy").write_text(FINE)
            another = look_until_low_is_indexed()
            looks.append(asyncio.run_coroutine_threadsafe(another, loop))
            # Long enough for that look to be handed on first.
            concurrent.futures.wait(looks, timeout=1.0)
            return found

        await editor.reindex()
        await editor.open("m.ivy")
        low.unlink()
        resolver.refresh_if_moved = look_as_another_begins
        if first == "tool-call":
            editor.server.event_loop = loop
            tools = ToolContext.from_lsp_server(editor.server)
            await asyncio.to_thread(tools.follow_workspace_files)
        else:
            await _open_other(editor)
        await asyncio.wait_for(asyncio.wrap_future(looks[0]), WAIT)
        await editor.settle()
        assert low_is_indexed()
        assert editor.lists("m.ivy")[-1] == editor.errors_now("m.ivy") == []

    asyncio.run(live())


def test_a_document_gets_its_list_when_the_look_at_the_folders_fails(editor, caplog):
    def fail():
        raise RuntimeError("no look")

    async def live():
        editor.server.indexer.resolver.folders_moved = fail
        await editor.open("m.ivy")
        assert editor.lists("m.ivy")[-1] == editor.errors_now("m.ivy") != []
        assert "The look at the workspace's folders before" in caplog.text

    asyncio.run(live())


def test_an_included_files_error_is_shown_once_when_the_file_arrives(editor):
    low = editor.folder / "low.ivy"
    low.unlink()

    async def live():
        await editor.reindex()
        await editor.open("m.ivy")
        low.write_text(BROKEN)
        await _open_other(editor)
        shown = editor.shown_on("low.ivy")[editor.uri("low.ivy")]
        # The first list cleared the file when it went.
        assert editor.lists("low.ivy") == [[], shown]

    asyncio.run(live())


@pytest.fixture
def low_goes_and_returns(editor):
    """Return a function that takes ``low`` away and brings it back, each seen.

    It takes the text ``low`` has when it is back, and what to do before that.
    """
    low = editor.folder / "low.ivy"

    async def go_and_return(text, before=lambda: None):
        low.unlink()
        await _open_other(editor)
        assert editor.lists("low.ivy")[-1] == []
        before()
        low.write_bytes(text)
        (editor.folder / "o.ivy").write_text(FINE)
        await editor.open("o.ivy")

    return go_and_return


@pytest.mark.parametrize(
    "back",
    [BROKEN.encode(), FINE.encode(), b"\xff\xfe"],
    ids=["same", "another-text", "not-text"],
)
def test_an_open_documents_errors_are_shown_again_when_its_own_file_returned(
    back, editor, low_goes_and_returns
):
    """They are those of the open text, whatever the file holds now."""

    async def live():
        await editor.open("low.ivy")
        [shown] = editor.lists("low.ivy")
        assert shown != []
        await low_goes_and_returns(back)
        assert editor.lists("low.ivy") == [shown, [], shown]
        assert await editor.pull("low.ivy") == shown

    asyncio.run(live())


def test_an_open_documents_errors_are_shown_again_after_the_parser_lock_was_lost(
    editor, low_goes_and_returns, retry_waits
):
    indexer = editor.server.indexer
    read_file, parse = indexer.reindex_own_file, editor.server.parser.parse

    def lose_the_lock(*_args):
        indexer.reindex_own_file, editor.server.parser.parse = read_file, parse
        raise TimeoutError("busy")

    def lock_the_parser():
        indexer.reindex_own_file = lose_the_lock

    async def live():
        await editor.open("low.ivy", BROKEN + "type t\n")
        [shown] = editor.lists("low.ivy")
        assert shown != []
        await low_goes_and_returns(BROKEN.encode(), lock_the_parser)
        assert indexer.reindex_own_file == read_file
        assert editor.lists("low.ivy")[-1] == shown

    asyncio.run(live())


def test_a_document_closed_as_its_own_file_returns_gets_no_list(
    editor, low_goes_and_returns, monkeypatch
):
    indexer = editor.server.indexer
    read_file, loops = indexer.reindex_own_file, []

    def close_at_the_read(path, generation):
        if os.path.basename(path) == "low.ivy":
            asyncio.run_coroutine_threadsafe(
                editor.close_now("low.ivy"), *loops
            ).result()
        return read_file(path, generation)

    async def live():
        loops.append(asyncio.get_running_loop())
        await editor.open("low.ivy")
        await low_goes_and_returns(
            BROKEN.encode(),
            lambda: monkeypatch.setattr(indexer, "reindex_own_file", close_at_the_read),
        )
        assert not editor.is_open("low.ivy")
        assert editor.shown_on("low.ivy") == {}

    asyncio.run(live())


def test_an_included_files_error_is_shown_again_when_no_list_missed_the_file(
    editor, retry_waits
):
    """Each parse loses the lock while ``low`` is gone, so ``m`` keeps its report."""
    low, indexer = editor.folder / "low.ivy", editor.server.indexer
    read_files, parse = indexer.reindex_named, editor.server.parser.parse

    def lose_the_lock(*_args):
        raise TimeoutError("busy")

    async def live():
        await editor.open("m.ivy")
        shown = editor.shown_on("low.ivy")
        assert shown != {}
        indexer.reindex_named = editor.server.parser.parse = lose_the_lock
        low.unlink()
        await _open_other(editor)
        await editor.settle()
        assert editor.shown_on("low.ivy") == {}
        indexer.reindex_named, editor.server.parser.parse = read_files, parse
        low.write_text(BROKEN)
        (editor.folder / "o.ivy").write_text(FINE)
        await editor.open("o.ivy")
        assert editor.shown_on("low.ivy") == shown

    asyncio.run(live())


@pytest.fixture
def low_moves_during_next_list(editor, monkeypatch):
    """Return a function that has ``low`` move as the next list of ``m`` is made.

    It takes whether ``low`` goes and returns, or comes and goes; whether only the
    parse of the text meets it so; and what to await once the list is made. The errors
    of that list are put down in ``made``.
    """
    low, make, due = editor.folder / "low.ivy", compute.compute_diagnostics, []

    def move(there):
        low.write_text(FINE) if there else low.unlink()

    def make_it(parser, source, path, *rest, **kwargs):
        if not due or os.path.basename(path) != "m.ivy":
            return make(parser, source, path, *rest, **kwargs)
        returns, in_the_parse, act, loop = due.pop()
        if in_the_parse:
            parse = parser.parse

            def parse_as_it_moved(*args):
                parser.parse = parse
                move(not returns)
                return parse(*args)

            parser.parse = parse_as_it_moved
        else:
            move(not returns)
        made = make(parser, source, path, *rest, **kwargs)
        move(returns)
        arrange.made.append(errors_of(made))
        if act is not None:
            asyncio.run_coroutine_threadsafe(act(), loop).result()
        return made

    monkeypatch.setattr(compute, "compute_diagnostics", make_it)
    monkeypatch.setattr(publisher, "compute_diagnostics", make_it)

    def arrange(returns, in_the_parse=False, act=None):
        due.append((returns, in_the_parse, act, asyncio.get_running_loop()))

    arrange.made = []
    return arrange


async def _look_at_a_tool_call(editor):
    """Have the server look at the folders, as an MCP tool call does."""
    editor.server.event_loop = asyncio.get_running_loop()
    ToolContext.from_lsp_server(editor.server).follow_workspace_files()
    await editor.settle()


async def _show_model(editor):
    """Ask for the model of ``m``, and return the reply."""
    document = {"uri": editor.uri("m.ivy")}
    params = {"textDocument": document, "workDoneToken": None}
    reply = await editor._handlers["ivy/showModel"](namedtuple_params(params))
    await editor.settle()
    return reply


#: What has the server look at the folders, with no file added or gone since.
LOOKS = {
    "document-event": lambda editor: editor.open("n.ivy"),
    "tool-call": _look_at_a_tool_call,
    "model": _show_model,
}


#: The makers of a list that read the includes once. A verify makes its list again.
ONCE = {name: made for name, made in LISTS.items() if name != "verify"}
RETURNS = pytest.mark.parametrize(
    "returns", [True, False], ids=["went-and-returned", "came-and-went"]
)


def _with_n(editor, low_is_there):
    (editor.folder / "n.ivy").write_text(FINE)
    if low_is_there:
        (editor.folder / "low.ivy").write_text(FINE)
    else:
        (editor.folder / "low.ivy").unlink()


@RETURNS
@pytest.mark.parametrize("make, before", ONCE.values(), ids=ONCE.keys())
def test_the_next_look_mends_a_list_during_which_an_include_moved(
    make, before, returns, editor, low_moves_during_next_list
):
    """No file was added or gone at that look: only a folder's time changed."""
    _with_n(editor, returns)

    async def live():
        await editor.reindex()
        for event in before:
            await getattr(editor, event)("m.ivy")
        low_moves_during_next_list(returns)
        await make(editor)
        assert len(low_moves_during_next_list.made) == 1
        await editor.open("n.ivy")
        assert editor.lists("m.ivy")[-1] == editor.errors_now("m.ivy")
        assert (editor.lists("m.ivy")[-1] == []) == returns
        assert await editor.pull("m.ivy") == editor.lists("m.ivy")[-1]

    asyncio.run(live())


@RETURNS
@pytest.mark.parametrize("look", LOOKS.values(), ids=LOOKS.keys())
@pytest.mark.parametrize("in_the_parse", [True, False], ids=["parse", "whole-list"])
def test_every_look_mends_a_list_whose_missing_includes_are_not_those_of_now(
    in_the_parse, look, returns, editor, low_moves_during_next_list
):
    _with_n(editor, returns)

    async def live():
        await editor.reindex()
        low_moves_during_next_list(returns, in_the_parse)
        await editor.open("m.ivy")
        assert low_moves_during_next_list.made == [editor.lists("m.ivy")[-1]]
        await look(editor)
        assert editor.lists("m.ivy")[-1] == editor.errors_now("m.ivy")
        assert (editor.lists("m.ivy")[-1] == []) == returns

    asyncio.run(live())


@RETURNS
def test_a_list_that_is_ready_after_the_look_that_saw_its_include_move_is_mended(
    returns, editor, low_moves_during_next_list
):
    """The look finds no list of ``m`` to mend, and no later look sees the move."""
    _with_n(editor, returns)

    async def look():
        await _to_its_end(editor.open_now("n.ivy"))
        assert editor.lists("m.ivy") == []

    async def live():
        await editor.reindex()
        low_moves_during_next_list(returns, act=look)
        await editor.open("m.ivy")
        assert low_moves_during_next_list.made == editor.lists("m.ivy")[:1]
        assert editor.lists("m.ivy")[-1] == editor.errors_now("m.ivy")
        assert (editor.lists("m.ivy")[-1] == []) == returns

    asyncio.run(live())


def test_a_list_of_a_passs_parse_is_mended_when_the_look_came_between_the_two(
    editor,
):
    """The pass of ``x`` parses ``m`` while ``low`` is gone. Then ``low`` is back.

    The look finds the list that ``m`` had before, which is right again.
    """
    _with_n(editor, True)
    low, indexer = editor.folder / "low.ivy", editor.server.indexer
    (editor.folder / "x.ivy").write_text(FINE)
    (editor.folder / "m.ivy").write_text(INCLUDES_LOW + "include x\n")
    reindex = indexer.reindex_includers

    async def live():
        loop = asyncio.get_running_loop()

        def reindex_without_low(filepath, generation):
            indexer.reindex_includers = reindex
            low.unlink()
            result = reindex(filepath, generation)
            low.write_text(FINE)
            look = _to_its_end(editor.open_now("n.ivy"))
            asyncio.run_coroutine_threadsafe(look, loop).result()
            return result

        await editor.reindex()
        await editor.open("m.ivy")
        await editor.open("x.ivy")
        await editor.edit("x.ivy", FINE + "type t\n")
        indexer.reindex_includers = reindex_without_low
        await editor.save("x.ivy")
        assert indexer.reindex_includers == reindex
        assert editor.lists("m.ivy")[-1] == editor.errors_now("m.ivy") == []

    asyncio.run(live())


def _have_open(editor, text):
    """Have the editor open ``m``; the server has not come to the event yet."""
    editor.server.workspace.put_text_document(
        lsp.TextDocumentItem(editor.uri("m.ivy"), "ivy", 1, text)
    )


@pytest.mark.parametrize("ask", ["open", "pull"])
def test_a_list_of_a_parse_that_the_index_made_before_the_look_is_mended(ask, editor):
    """The index read ``m`` while ``low`` was gone, and has not read it again."""
    _with_n(editor, True)
    low, indexer = editor.folder / "low.ivy", editor.server.indexer
    read = indexer.reindex_own_file

    def read_without_low(filepath, generation):
        indexer.reindex_own_file = read
        low.unlink()
        result = read(filepath, generation)
        low.write_text(FINE)
        return result

    async def live():
        await editor.reindex()
        indexer.reindex_own_file = read_without_low
        await editor.open("m.ivy")
        await editor.open("n.ivy")
        assert editor.lists("m.ivy")[-1] == []
        await editor.close("m.ivy")
        if ask == "open":
            await editor.open("m.ivy")
        else:
            _have_open(editor, INCLUDES_LOW)
            await editor.pull("m.ivy")
            await editor.settle()
        assert editor.lists("m.ivy")[-1] == await editor.pull("m.ivy") == []

    asyncio.run(live())


@RETURNS
@pytest.mark.parametrize("text", [INCLUDES_LOW, UNSAVED], ids=["indexed", "unsaved"])
def test_a_pulls_list_that_is_ready_after_the_look_is_mended(
    text, returns, editor, low_moves_during_next_list
):
    """The pull comes before the server has come to the document's open."""
    _with_n(editor, returns)

    async def look():
        await _to_its_end(editor.open_now("n.ivy"))

    async def live():
        await editor.reindex()
        _have_open(editor, text)
        low_moves_during_next_list(returns, act=look)
        assert [await editor.pull("m.ivy")] == low_moves_during_next_list.made
        await editor.settle()
        assert await editor.pull("m.ivy") == editor.errors_now("m.ivy")
        assert (await editor.pull("m.ivy") == []) == returns

    asyncio.run(live())


def test_a_look_mends_a_list_that_misses_an_include_of_an_included_file(
    editor, low_moves_during_next_list
):
    (editor.folder / "mid.ivy").write_text(INCLUDES_LOW)
    (editor.folder / "m.ivy").write_text("#lang ivy1.7\ninclude mid\n")
    _with_n(editor, True)

    async def live():
        await editor.reindex()
        low_moves_during_next_list(True)
        await editor.open("m.ivy")
        assert editor.lists("m.ivy")[-1] != []
        await editor.open("n.ivy")
        assert editor.lists("m.ivy")[-1] == editor.errors_now("m.ivy") == []
        assert editor.shown_on("mid.ivy") == {}

    asyncio.run(live())


@pytest.mark.parametrize("missing", [True, False], ids=["low-missing", "low-there"])
def test_a_look_parses_no_document_whose_missing_includes_are_those_of_now(
    missing, editor, parses
):
    _with_n(editor, not missing)

    async def live():
        await editor.reindex()
        await editor.open("m.ivy")
        shown = list(editor.lists("m.ivy"))
        (editor.folder / "notes.txt").write_text("a folder has changed")
        parses.texts.clear()
        await editor.open("n.ivy")
        assert INCLUDES_LOW not in parses.texts
        assert editor.lists("m.ivy") == shown

    asyncio.run(live())


@pytest.mark.parametrize("change", ["edited", "closed"])
def test_a_look_parses_no_text_that_was_edited_or_closed_as_it_was_checked(
    change, editor, low_moves_during_next_list, parses
):
    _with_n(editor, True)
    resolver = editor.server.indexer.resolver
    resolve = resolver.resolve

    async def change_m():
        if change == "closed":
            await editor.close_now("m.ivy")
        else:
            await editor.edit_now("m.ivy", UNSAVED)

    async def live():
        loop = asyncio.get_running_loop()

        def change_m_at_its_check(name, from_file):
            resolver.resolve = resolve
            asyncio.run_coroutine_threadsafe(change_m(), loop).result()
            return resolve(name, from_file)

        await editor.reindex()
        low_moves_during_next_list(True)
        await editor.open("m.ivy")
        assert editor.lists("m.ivy")[-1] != []
        parses.texts.clear()
        resolver.resolve = change_m_at_its_check
        await editor.open("n.ivy")
        assert resolver.resolve == resolve
        assert INCLUDES_LOW not in parses.texts
        assert parses.texts.count(UNSAVED) == (change == "edited")
        assert editor.lists("m.ivy")[-1] == []

    asyncio.run(live())


def test_a_verify_without_a_staging_folder_misses_no_include_that_went_and_returned(
    editor, monkeypatch
):
    """The server could not make the folder at its start, and goes on without it."""
    low, make = editor.folder / "low.ivy", IncludeResolver.create_staging_directory
    low.write_text(FINE)

    def fail(*_args):
        raise OSError("no space")

    def go_on_without(resolver):
        with contextlib.suppress(OSError):
            make(resolver)

    async def goes_and_returns():
        low.unlink()
        low.write_text(FINE)

    async def live():
        assert bare.server.indexer.resolver.staging_dir is None
        await bare.open("m.ivy")
        await bare.verify("m.ivy")
        assert bare.lists("m.ivy")[-1] == [(2, "module low.ivy not found")]
        await bare.verify("m.ivy", goes_and_returns)
        assert bare.lists("m.ivy")[-1] == bare.errors_now("m.ivy") == []

    monkeypatch.setattr(FlatStagingStrategy, "prepare", fail)
    monkeypatch.setattr(IncludeResolver, "create_staging_directory", go_on_without)
    with IncludeEditor(editor.folder) as bare:
        _ivy_reports_an_error(bare, "module low.ivy not found")
        asyncio.run(live())


def test_a_model_is_shown_where_a_file_that_arrived_since_the_last_look_is_linked(
    editor,
):
    low = editor.folder / "low.ivy"
    low.unlink()
    staged = os.path.join(editor.server.indexer.resolver.staging_dir, "low.ivy")
    found = []

    async def ivy_looks_for_low():
        found.append(os.path.exists(staged))

    async def live():
        await editor.reindex()
        await editor.open("m.ivy")
        low.write_text(FINE)
        editor.ivy.meanwhile = ivy_looks_for_low
        assert (await _show_model(editor))["success"]
        assert found == [True]
        assert editor.server.indexer.indexed_parse(str(low), FINE) is not None
        assert editor.lists("m.ivy")[-1] == []

    asyncio.run(live())


def test_a_model_is_shown_through_no_test_that_went_since_the_last_look(editor):
    test = editor.folder / "t.ivy"
    test.write_text("#lang ivy1.7\ninclude m\naction f\nexport f\n")

    async def live():
        await editor.reindex()
        await _show_model(editor)
        test.unlink()
        await _show_model(editor)
        assert [call.argv[-1] for call in editor.ivy.calls] == ["t.ivy", "m.ivy"]

    asyncio.run(live())


def test_a_recompile_of_all_tests_takes_none_that_went_since_the_last_look(editor):
    tests = [editor.folder / "m_tests" / f"{name}_test.ivy" for name in "tu"]
    tests[0].parent.mkdir()
    for test in tests:
        test.write_text(FINE + "action f\nexport f\n")
    compiled = []

    async def live():
        await editor.reindex()
        pipeline = editor.server.analysis_pipeline = MagicMock()
        pipeline.get_pipeline_state.return_value = {}
        pipeline.run_bulk_tier3 = lambda files, **_: compiled.extend(files)
        tests[0].unlink()
        reply = await editor._handlers["ivy/recompileAll"](None)
        await editor.settle()
        assert (reply["success"], reply["testFileCount"]) == (True, 1)
        assert compiled == [str(tests[1])]

    asyncio.run(live())


@pytest.mark.parametrize("says", ["of Ivy's", None], ids=["ivy-error", "ivy-ok"])
def test_what_ivy_said_stays_when_the_file_is_opened_after_a_later_verifys_list(
    says, editor, hold_next_list, parses
):
    """The later verify's list is only shown, as the file is not open yet.

    Then the file is opened, and the older verify ends before the open has its list.
    """
    text = INCLUDES_LOW + "relation = q\n"
    (editor.folder / "low.ivy").write_text(FINE)
    (editor.folder / "m.ivy").write_text(text)
    from_ivy = [] if says is None else [(2, says)]
    if says is not None:
        _ivy_reports_an_error(editor, says)

    async def a_folder_changes(name):
        (editor.folder / name).write_text(FINE)
        await _to_its_end(editor.open_now(name))

    async def it_loses_its_second_list():
        await a_folder_changes("n.ivy")
        parses.to_lose = [text]

    async def a_later_verify_ends_and_the_file_is_opened():
        hold_next_list("m.ivy", it_loses_its_second_list)
        await _to_its_end(editor.verify_now("m.ivy"))
        assert parses.to_lose == []
        assert editor.server.diagnostic_cache.get(editor.uri("m.ivy")) is None
        _have_open(editor, text)

    async def the_first_list_is_made():
        await a_folder_changes("p.ivy")
        hold_next_list("m.ivy", a_later_verify_ends_and_the_file_is_opened)

    async def live():
        await editor.reindex()
        hold_next_list("m.ivy", the_first_list_is_made)
        await editor.verify_now("m.ivy")
        await editor.settle()
        own = [(3, "syntax error (unexpected token '=')")]
        assert editor.lists("m.ivy")[0] == [*own, *from_ivy]
        # Ivy's word is shown at once, and nothing over the list without a word of it.
        assert editor.lists("m.ivy")[-1] == (from_ivy or own)
        await editor.open("m.ivy", text)
        assert editor.lists("m.ivy")[-1] == [*own, *from_ivy]
        assert await editor.pull("m.ivy") == [*own, *from_ivy]

    asyncio.run(live())


@pytest.mark.parametrize("pulled", [False, True], ids=["none-stored", "older-texts"])
def test_a_verify_that_loses_its_only_list_shows_nothing_over_a_later_verifys(
    pulled, editor, hold_next_list, parses
):
    """The file is not open, and the later verify's list was only shown."""
    text = INCLUDES_LOW + "relation = q\n"
    (editor.folder / "low.ivy").write_text(FINE)
    _ivy_reports_an_error(editor, "of Ivy's")

    async def it_loses_its_second_list():
        (editor.folder / "n.ivy").write_text(FINE)
        await _to_its_end(editor.open_now("n.ivy"))
        parses.to_lose = [text]

    async def a_later_verify_ends():
        hold_next_list("m.ivy", it_loses_its_second_list)
        await _to_its_end(editor.verify_now("m.ivy"))
        assert parses.to_lose == []
        parses.to_lose = [text]

    async def live():
        if pulled:
            await editor.pull("m.ivy")
        (editor.folder / "m.ivy").write_text(text)
        await editor.reindex()
        await editor.verify("m.ivy", a_later_verify_ends)
        assert (parses.to_lose, hold_next_list.lost) == ([], ["m.ivy", "m.ivy"])
        shown = [(3, "syntax error (unexpected token '=')"), (2, "of Ivy's")]
        assert editor.lists("m.ivy") == [shown]
        assert await editor.pull("m.ivy") == shown[:1]

    asyncio.run(live())


def test_a_verify_that_loses_its_only_list_puts_ivys_word_over_a_later_stored_list(
    editor, parses
):
    """The file is not open. Ivy finds no error any more in the older verify's run."""
    text = INCLUDES_LOW + "relation = q\n"
    (editor.folder / "low.ivy").write_text(FINE)
    (editor.folder / "m.ivy").write_text(text)
    ivy_ok = editor.ivy.reply
    _ivy_reports_an_error(editor, "of Ivy's")
    own = [(3, "syntax error (unexpected token '=')")]

    async def a_later_verify_ends():
        await _to_its_end(editor.verify_now("m.ivy"))
        assert editor.lists("m.ivy") == [[*own, (2, "of Ivy's")]]
        editor.ivy.reply = ivy_ok
        parses.to_lose = [text]

    async def live():
        await editor.reindex()
        await editor.verify("m.ivy", a_later_verify_ends)
        assert parses.to_lose == []
        assert editor.lists("m.ivy")[-1] == await editor.pull("m.ivy") == own

    asyncio.run(live())
