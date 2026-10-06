"""Tests for what an open or a save does, and in which order.

An event re-indexes its own file, analyses it and publishes; the files that
include it are re-indexed afterwards, in the background, and diagnostics are
then published again. Of several events of one file the newest runs every
step. A re-index that loses the parser lock is retried, not dropped.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from unittest.mock import MagicMock

import pytest
from lsprotocol import types as lsp

from ivy_lsp.core.indexer.scope_manager import ReindexPass
from ivy_lsp.infra.observability.core import call_context, get_call_id
from ivy_lsp.lsp.diagnostics import publisher as pub_module
from tests.test_pull_diagnostics import (
    _make_diag,
    _make_server_mock,
    _register_handlers,
)

URI = "file:///ws/saved.ivy"
PATH = "/ws/saved.ivy"


class _IndexerScript:
    """The behaviour behind a scripted indexer: real generations, scripted steps.

    Each re-index step records its call and the call id it ran under, waits at
    a gate when one is set, raises the next scripted effect, and answers as the
    real routine would: superseded when a newer generation of the file exists.
    """

    def __init__(self, includers: tuple[str, ...] = ()) -> None:
        self._lock = threading.Lock()
        self._generations: dict[str, int] = {}
        self._effects: dict[str, list[BaseException | None]] = {}
        self._gates: dict[str, list[tuple[threading.Event, threading.Event]]] = {}
        self.includers = includers
        self.calls: list[tuple[str, str, int]] = []
        self.call_ids: list[str | None] = []

    def next_generation(self, filepath: str) -> int:
        with self._lock:
            generation = self._generations.get(filepath, 0) + 1
            self._generations[filepath] = generation
            return generation

    def is_current(self, filepath: str, generation: int) -> bool:
        with self._lock:
            return self._generations.get(filepath) == generation

    def effects(self, step: str, *effects: BaseException | None) -> None:
        """Script what the next calls of *step* raise; None is a call that lands.

        The last effect repeats once the list is used up.
        """
        self._effects[step] = list(effects)

    def gate(self, step: str) -> tuple[threading.Event, threading.Event]:
        """Make the next call of *step* wait; returns (entered, release)."""
        pair = (threading.Event(), threading.Event())
        self._gates.setdefault(step, []).append(pair)
        return pair

    def steps(self, step: str) -> list[int]:
        """Return the generations *step* was called with, in call order."""
        with self._lock:
            return [g for s, _path, g in self.calls if s == step]

    def _enter(self, step: str, filepath: str, generation: int) -> None:
        with self._lock:
            self.calls.append((step, filepath, generation))
            self.call_ids.append(get_call_id())
            gates = self._gates.get(step)
            gate = gates.pop(0) if gates else None
            effects = self._effects.get(step)
            effect = None
            if effects:
                effect = effects.pop(0) if len(effects) > 1 else effects[0]
        if gate is not None:
            gate[0].set()
            assert gate[1].wait(5), "the gate was never released"
        if effect is not None:
            raise effect

    def own(self, filepath: str, generation: int) -> ReindexPass:
        self._enter("own", filepath, generation)
        if not self.is_current(filepath, generation):
            return ReindexPass(superseded=True)
        return ReindexPass(superseded=False, written=(filepath,))

    def includers_step(self, filepath: str, generation: int) -> ReindexPass:
        self._enter("includers", filepath, generation)
        if not self.is_current(filepath, generation):
            return ReindexPass(superseded=True)
        return ReindexPass(superseded=False, written=self.includers)

    def whole(self, filepath: str, generation: int) -> ReindexPass:
        self._enter("whole", filepath, generation)
        if not self.is_current(filepath, generation):
            return ReindexPass(superseded=True)
        return ReindexPass(superseded=False, written=(filepath, *self.includers))


def _make_indexer(includers: tuple[str, ...] = ()) -> tuple[MagicMock, _IndexerScript]:
    """Return a mock indexer driven by a script, and the script."""
    script = _IndexerScript(includers)
    indexer = MagicMock()
    indexer.next_reindex_generation.side_effect = script.next_generation
    indexer.is_current_generation.side_effect = script.is_current
    indexer.reindex_own_file.side_effect = script.own
    indexer.reindex_includers.side_effect = script.includers_step
    indexer.reindex_file_with_dependents.side_effect = script.whole
    indexer.indexed_parse.return_value = None
    return indexer, script


def _server_with(indexer: MagicMock):
    """Return a server mock holding *indexer*, with its handlers registered."""
    server = _make_server_mock()
    server.indexer = indexer
    handlers, _ = _register_handlers(server)
    return server, handlers


def _event(handlers, method: str, uri: str = URI):
    params = MagicMock()
    params.text_document.uri = uri
    return handlers[method](params)


def _open(handlers, uri: str = URI):
    return _event(handlers, lsp.TEXT_DOCUMENT_DID_OPEN, uri)


def _save(handlers, uri: str = URI):
    return _event(handlers, lsp.TEXT_DOCUMENT_DID_SAVE, uri)


async def _until(predicate, timeout_s: float = 2.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    while not predicate() and loop.time() < deadline:
        await asyncio.sleep(0.01)
    assert predicate(), "the awaited condition never held"


def _records(caplog, phase: str) -> list[tuple[str, dict]]:
    """Return (message, data) for each structured record of ``[DIA:<phase>]``."""
    found = []
    prefix = f"[DIA:{phase}] "
    for record in caplog.records:
        text = record.getMessage()
        if text.startswith(prefix):
            message, _, data = text[len(prefix) :].partition(" | ")
            found.append((message, json.loads(data) if data else {}))
    return found


# ===========================================================================
# 1. An event re-indexes its own file, publishes, then re-indexes includers
# ===========================================================================


class TestOwnFileThenPublishThenIncluders:
    """The first published diagnostics of an event wait for its own file only."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("fire", [_open, _save], ids=["open", "save"])
    async def test_an_event_reindexes_its_own_file(self, fire):
        indexer, script = _make_indexer()
        _server, handlers = _server_with(indexer)

        await fire(handlers)

        assert script.steps("own") == [1]
        assert indexer.reindex_own_file.call_args[0][0] == PATH

    @pytest.mark.asyncio
    async def test_did_open_skips_reindex_for_non_ivy(self):
        indexer, script = _make_indexer()
        _server, handlers = _server_with(indexer)

        await _open(handlers, "file:///notes.md")

        assert script.calls == []
        indexer.next_reindex_generation.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("fire", [_open, _save], ids=["open", "save"])
    async def test_the_own_file_reindex_precedes_diagnostics(self, fire, monkeypatch):
        order: list[str] = []
        indexer, script = _make_indexer()
        indexer.reindex_own_file.side_effect = lambda path, generation: (
            order.append("reindex") or script.own(path, generation)
        )
        monkeypatch.setattr(
            pub_module,
            "compute_diagnostics",
            lambda *a, **k: order.append("compute_diagnostics") or [],
        )
        _server, handlers = _server_with(indexer)

        await fire(handlers)

        assert order == ["reindex", "compute_diagnostics"]

    @pytest.mark.asyncio
    async def test_a_saves_diagnostics_are_published_before_any_includer_is_parsed(
        self,
    ):
        order: list[str] = []
        indexer, script = _make_indexer(includers=("/ws/includer.ivy",))
        indexer.reindex_own_file.side_effect = lambda path, generation: (
            order.append("own") or script.own(path, generation)
        )
        indexer.reindex_includers.side_effect = lambda path, generation: (
            order.append("includers") or script.includers_step(path, generation)
        )
        server, handlers = _server_with(indexer)
        server.text_document_publish_diagnostics.side_effect = (
            lambda params: order.append("publish")
        )

        await _save(handlers)
        await _until(lambda: "includers" in order)

        assert order == ["own", "publish", "includers"]
        assert script.steps("includers") == [1]

    @pytest.mark.asyncio
    async def test_reindex_failure_does_not_block_diagnostics(self):
        indexer, script = _make_indexer()
        script.effects("own", RuntimeError("indexer exploded"))
        server, handlers = _server_with(indexer)

        await _open(handlers)
        await asyncio.sleep(0.05)

        server.text_document_publish_diagnostics.assert_called()
        assert script.steps("includers") == [], "no pass follows a failed own file"

    @pytest.mark.asyncio
    async def test_a_lost_lock_does_not_block_diagnostics(self, monkeypatch):
        monkeypatch.setattr(pub_module, "_REINDEX_RETRY_DELAYS_S", (5.0,))
        indexer, script = _make_indexer()
        script.effects("own", TimeoutError("lock busy"))
        server, handlers = _server_with(indexer)

        await _save(handlers)

        server.text_document_publish_diagnostics.assert_called()
        assert script.steps("includers") == [], "the retry owns the dirty set"

    @pytest.mark.asyncio
    async def test_did_change_does_not_reindex(self):
        indexer, script = _make_indexer()
        _server, handlers = _server_with(indexer)

        await _event(handlers, lsp.TEXT_DOCUMENT_DID_CHANGE)

        assert script.calls == []


# ===========================================================================
# 2. Of several events of one file, the newest runs every step
# ===========================================================================


class TestTheNewestEventWins:
    """A queued event that has not started is dropped; a running one stops."""

    @pytest.mark.asyncio
    async def test_of_three_saves_queued_together_only_the_newest_runs_every_step(
        self,
    ):
        indexer, script = _make_indexer(includers=("/ws/includer.ivy",))
        server, handlers = _server_with(indexer)
        entered, release = script.gate("own")

        first = asyncio.ensure_future(_save(handlers))
        await _until(entered.is_set)
        second = asyncio.ensure_future(_save(handlers))
        third = asyncio.ensure_future(_save(handlers))
        await _until(lambda: indexer.next_reindex_generation.call_count == 3)
        release.set()
        await asyncio.gather(first, second, third)
        await _until(lambda: script.steps("includers") != [])
        await asyncio.sleep(0.05)

        assert script.steps("own") == [1, 3], "the queued save was not dropped"
        assert script.steps("includers") == [3], "an older save parsed an includer"
        assert server.text_document_publish_diagnostics.call_count == 1

    @pytest.mark.asyncio
    async def test_a_newer_save_stops_a_running_includer_pass(self):
        indexer, script = _make_indexer(includers=("/ws/includer.ivy",))
        server, handlers = _server_with(indexer)
        entered, release = script.gate("includers")

        await _save(handlers)
        await _until(entered.is_set)
        newer = asyncio.ensure_future(_save(handlers))
        await _until(lambda: indexer.next_reindex_generation.call_count == 2)
        release.set()
        await newer
        await _until(lambda: script.steps("includers") == [1, 2])
        await asyncio.sleep(0.05)

        assert script.steps("own") == [1, 2]
        assert server.text_document_publish_diagnostics.call_count == 2

    @pytest.mark.asyncio
    async def test_typing_after_a_save_stops_its_analysis_and_not_its_reindex(
        self, monkeypatch
    ):
        computed: list[str] = []
        monkeypatch.setattr(
            pub_module,
            "compute_diagnostics",
            lambda *a, **k: computed.append("compute_diagnostics") or [],
        )
        indexer, script = _make_indexer(includers=("/ws/includer.ivy",))
        server, handlers = _server_with(indexer)
        doc = server.workspace.get_text_document.return_value
        entered, release = script.gate("own")

        saving = asyncio.ensure_future(_save(handlers))
        await _until(entered.is_set)
        doc.version = 2
        release.set()
        await saving
        await _until(lambda: script.steps("includers") == [1])

        assert script.steps("own") == [1]
        assert computed == [], "the diagnostics step ran for an older version"
        server.text_document_publish_diagnostics.assert_not_called()


# ===========================================================================
# 3. A re-index that loses the parser lock is retried, not dropped
# ===========================================================================


class TestReindexRetriesAfterALockTimeout:
    """A lost lock leaves publishing to go on and the whole dirty set to a retry."""

    @pytest.mark.asyncio
    async def test_a_lock_timeout_is_retried_until_the_reindex_lands(self, monkeypatch):
        monkeypatch.setattr(pub_module, "_REINDEX_RETRY_DELAYS_S", (0.0, 0.0, 0.0))
        indexer, script = _make_indexer()
        script.effects("own", TimeoutError("busy"))
        script.effects("whole", TimeoutError("busy"), None)
        server, handlers = _server_with(indexer)

        await _save(handlers)
        server.text_document_publish_diagnostics.assert_called()
        await _until(lambda: len(script.steps("whole")) == 2)
        await asyncio.sleep(0.05)  # a landed retry is the last one

        assert script.steps("own") == [1]
        assert script.steps("whole") == [1, 1]

    @pytest.mark.asyncio
    async def test_the_retry_gives_up_after_its_attempts_and_says_so(
        self, monkeypatch, caplog
    ):
        monkeypatch.setattr(pub_module, "_REINDEX_RETRY_DELAYS_S", (0.0, 0.0))
        indexer, script = _make_indexer()
        script.effects("own", TimeoutError("busy"))
        script.effects("whole", TimeoutError("busy"))
        _server, handlers = _server_with(indexer)

        with caplog.at_level("WARNING"):
            await _save(handlers)
            await _until(lambda: "abandoned" in caplog.text)

        assert script.steps("whole") == [1, 1]
        assert "abandoned after 2 retries" in caplog.text

    @pytest.mark.asyncio
    async def test_a_newer_save_supersedes_the_pending_retry(self, monkeypatch):
        monkeypatch.setattr(pub_module, "_REINDEX_RETRY_DELAYS_S", (0.2,))
        indexer, script = _make_indexer()
        script.effects("own", TimeoutError("busy"), None)
        _server, handlers = _server_with(indexer)

        await _save(handlers)
        await _save(handlers)
        await asyncio.sleep(0.4)

        assert script.steps("own") == [1, 2]
        assert script.steps("whole") == [], "the pending retry ran after a newer save"

    @pytest.mark.asyncio
    async def test_a_failure_that_is_not_a_lock_timeout_is_not_retried(
        self, monkeypatch
    ):
        monkeypatch.setattr(pub_module, "_REINDEX_RETRY_DELAYS_S", (0.0,))
        indexer, script = _make_indexer()
        script.effects("own", RuntimeError("indexer exploded"))
        _server, handlers = _server_with(indexer)

        await _save(handlers)
        await asyncio.sleep(0.1)

        assert script.steps("own") == [1]
        assert script.steps("whole") == []

    @pytest.mark.asyncio
    async def test_an_includer_pass_that_loses_the_lock_is_retried(self, monkeypatch):
        monkeypatch.setattr(pub_module, "_REINDEX_RETRY_DELAYS_S", (0.0,))
        indexer, script = _make_indexer(includers=("/ws/includer.ivy",))
        script.effects("includers", TimeoutError("busy"))
        _server, handlers = _server_with(indexer)

        await _save(handlers)
        await _until(lambda: script.steps("whole") == [1])

        assert script.steps("includers") == [1]


# ===========================================================================
# 4. A pass that lands in the background publishes again
# ===========================================================================


class TestABackgroundPassRepublishes:
    """Diagnostics are published again for the open documents a pass wrote."""

    @staticmethod
    def _open_documents(server, *uris: str) -> None:
        doc = server.workspace.get_text_document.return_value
        server.workspace.text_documents = {uri: doc for uri in uris}

    @staticmethod
    def _published_uris(server) -> list[str]:
        calls = server.text_document_publish_diagnostics.call_args_list
        return [call.args[0].uri for call in calls]

    @pytest.mark.asyncio
    async def test_a_retry_that_lands_republishes(self, monkeypatch):
        monkeypatch.setattr(pub_module, "_REINDEX_RETRY_DELAYS_S", (0.0,))
        monkeypatch.setattr(
            pub_module, "compute_diagnostics", lambda *a, **k: [_make_diag("late")]
        )
        indexer, script = _make_indexer()
        script.effects("own", TimeoutError("busy"))
        indexer.indexed_parse.return_value = MagicMock(success=True)
        server, handlers = _server_with(indexer)
        self._open_documents(server, URI)

        await _save(handlers)
        await _until(lambda: len(self._published_uris(server)) == 2)

        assert script.steps("whole") == [1]
        assert self._published_uris(server) == [URI, URI]

    @pytest.mark.asyncio
    async def test_an_includer_pass_republishes_the_open_documents_it_wrote(
        self, monkeypatch
    ):
        monkeypatch.setattr(pub_module, "compute_diagnostics", lambda *a, **k: [])
        includer_uri = "file:///ws/includer.ivy"
        indexer, _script = _make_indexer(includers=("/ws/includer.ivy",))
        indexer.indexed_parse.return_value = MagicMock(success=True)
        server, handlers = _server_with(indexer)
        self._open_documents(server, URI, includer_uri, "file:///ws/unrelated.ivy")

        await _save(handlers)
        await _until(lambda: len(self._published_uris(server)) == 3)
        await asyncio.sleep(0.05)

        published = self._published_uris(server)
        assert published[0] == URI
        assert sorted(published[1:]) == sorted([URI, includer_uri])

    @pytest.mark.asyncio
    async def test_a_buffer_that_differs_from_the_index_is_not_republished(
        self, monkeypatch
    ):
        monkeypatch.setattr(pub_module, "compute_diagnostics", lambda *a, **k: [])
        indexer, script = _make_indexer(includers=("/ws/includer.ivy",))
        indexer.indexed_parse.return_value = None
        server, handlers = _server_with(indexer)
        self._open_documents(server, URI)

        await _save(handlers)
        await _until(lambda: script.steps("includers") == [1])
        await asyncio.sleep(0.05)

        assert self._published_uris(server) == [URI]

    @pytest.mark.asyncio
    async def test_one_document_that_fails_does_not_stop_the_others(self, monkeypatch):
        includer_uri = "file:///ws/includer.ivy"
        seen: list[str] = []

        def compute(_parser, _source, filepath, *_rest):
            seen.append(filepath)
            if len(seen) == 2:
                raise RuntimeError("diagnostics exploded")
            return []

        monkeypatch.setattr(pub_module, "compute_diagnostics", compute)
        indexer, _script = _make_indexer(includers=("/ws/includer.ivy",))
        indexer.indexed_parse.return_value = MagicMock(success=True)
        server, handlers = _server_with(indexer)
        self._open_documents(server, URI, includer_uri)

        await _save(handlers)
        await _until(lambda: len(seen) == 3)
        await asyncio.sleep(0.05)

        assert len(self._published_uris(server)) == 2


# ===========================================================================
# 5. The records a reading of the server's log needs
# ===========================================================================


class TestTheEventsRecords:
    """Each record carries the call id of the event it belongs to."""

    @pytest.mark.asyncio
    async def test_the_includer_pass_records_its_start_and_its_end(self, caplog):
        indexer, script = _make_indexer(includers=("/ws/a.ivy", "/ws/b.ivy"))
        _server, handlers = _server_with(indexer)

        with caplog.at_level(logging.INFO):
            with call_context("notif-test-save"):
                await _save(handlers)
            await _until(lambda: len(_records(caplog, "includers")) == 2)

        (started, start_data), (ended, end_data) = _records(caplog, "includers")
        assert started == "Includer pass started"
        assert ended == "Includer pass completed"
        assert start_data["call_id"] == end_data["call_id"] == "notif-test-save"
        assert start_data["filepath"] == end_data["filepath"] == PATH
        assert end_data["written"] == 2
        assert script.steps("includers") == [1]

    @pytest.mark.asyncio
    async def test_a_superseded_save_is_recorded(self, caplog):
        indexer, script = _make_indexer()
        _server, handlers = _server_with(indexer)
        entered, release = script.gate("own")

        with caplog.at_level(logging.INFO):
            with call_context("notif-older"):
                older = asyncio.ensure_future(_save(handlers))
            await _until(entered.is_set)
            with call_context("notif-newer"):
                newer = asyncio.ensure_future(_save(handlers))
            await _until(lambda: indexer.next_reindex_generation.call_count == 2)
            release.set()
            await asyncio.gather(older, newer)

        records = _records(caplog, "superseded")
        assert len(records) == 1
        message, data = records[0]
        assert message == "Document event superseded"
        assert data["call_id"] == "notif-older"
        assert data["filepath"] == PATH
        assert data["generation"] == 1

    @pytest.mark.asyncio
    async def test_a_superseded_includer_pass_is_recorded(self, caplog):
        indexer, script = _make_indexer(includers=("/ws/includer.ivy",))
        _server, handlers = _server_with(indexer)
        entered, release = script.gate("includers")

        with caplog.at_level(logging.INFO):
            with call_context("notif-older"):
                await _save(handlers)
            await _until(entered.is_set)
            newer = asyncio.ensure_future(_save(handlers))
            await _until(lambda: indexer.next_reindex_generation.call_count == 2)
            release.set()
            await newer
            await _until(lambda: len(_records(caplog, "superseded")) == 1)

        _message, data = _records(caplog, "superseded")[0]
        assert data["call_id"] == "notif-older"
        assert data["step"] == "includer pass"
        assert data["generation"] == 1

    @pytest.mark.asyncio
    async def test_a_worker_job_runs_under_the_events_call_id(self):
        indexer, script = _make_indexer(includers=("/ws/includer.ivy",))
        _server, handlers = _server_with(indexer)

        with call_context("notif-test-open"):
            await _open(handlers)
        await _until(lambda: script.steps("includers") == [1])

        assert script.call_ids == ["notif-test-open", "notif-test-open"]
