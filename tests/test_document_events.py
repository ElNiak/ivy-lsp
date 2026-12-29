"""Tests for what an open or a save does, and in which order.

An event re-indexes its own file, analyses it and publishes; the files that
include it are re-indexed afterwards, in the background, and diagnostics are
then published again. Of several events of one file the newest runs every
step. A re-index that loses the parser lock is retried, not dropped. The
server names each file whose counted rows were made from text the disk no
longer holds.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import logging
import os
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock
from urllib.parse import unquote

# Without the Ivy parser no open takes the parser lock, so a zero count of its uses
# proves nothing.
import ivy.ivy_parser  # noqa: F401
import pytest
from lsprotocol import types as lsp

from ivy_lsp.core.adapters.null_adapter import (
    NullAstEnrichmentAdapter,
    NullCompilerAdapter,
)
from ivy_lsp.core.adapters.protocols import CompileResult
from ivy_lsp.core.indexer.include_resolver import DiskRefresh, IncludeResolver
from ivy_lsp.core.indexer.scope_manager import OpenCheck, ReindexPass
from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer
from ivy_lsp.core.ivy_run import IvyRunner, ProcessRun, RunWorkspace
from ivy_lsp.core.parsing import parser_session
from ivy_lsp.core.parsing.parser_session import IvyParserWrapper
from ivy_lsp.core.semantic.analysis_pipeline import AnalysisPipeline
from ivy_lsp.core.semantic.model import SemanticModel
from ivy_lsp.core.workspace.unsaved_overlay import UnsavedOverlay
from ivy_lsp.infra.config import get_config
from ivy_lsp.infra.observability.core import (
    call_context,
    get_call_id,
    use_context_copying_default_executor,
)
from ivy_lsp.lsp import commands_helpers
from ivy_lsp.lsp.diagnostics import publisher as pub_module
from ivy_lsp.mcp.context import ToolContext
from tests.helpers import save_targets
from tests.helpers.mcp_helpers import extract_text
from tests.helpers.parser_sessions import count_parser_sessions
from tests.helpers.pull_diagnostics import (
    diagnostics_handlers,
    diagnostics_server,
    make_diagnostic,
)
from tests.helpers.scripted_interpreter import ScriptedInterpreter
from tests.helpers.spoiled_files import EACH_WAY_TO_SPOIL_A_FILE

URI = "file:///ws/saved.ivy"
PATH = "/ws/saved.ivy"
#: The buffer text of every document the server mock hands out.
SOURCE = "#lang ivy1.7\ntype cid\n"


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
        #: Whether the own-file step finds the content the index last read.
        self.unchanged = False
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
        if self.unchanged:
            return ReindexPass(superseded=False, written=(filepath,), unchanged=True)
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
    indexer.check_unchanged_open.return_value = OpenCheck(None, "not indexed")
    indexer.matches_indexed_content.return_value = False
    indexer.reindex_clock.return_value = 0
    indexer.include_graph.get_transitive_included_by.return_value = set(includers)
    return indexer, script


def _server_with(indexer: MagicMock):
    """Return a server mock holding *indexer*, with its handlers registered."""
    server = diagnostics_server()
    server.indexer = indexer
    handlers, _ = diagnostics_handlers(server)
    return server, handlers


def _open_as(doc, *uris: str) -> dict:
    """An open document at each of *uris*, with the text and version of *doc*."""
    return {
        uri: SimpleNamespace(uri=uri, source=doc.source, version=doc.version)
        for uri in uris
    }


class _GatedInterpreter(ScriptedInterpreter):
    """A scripted interpreter whose runs end only once ``may_finish`` is set."""

    def __init__(self, *output: str, **kwargs) -> None:
        super().__init__(*output, **kwargs)
        self.may_finish = asyncio.Event()

    async def run(self, argv, **kwargs) -> ProcessRun:
        await self.may_finish.wait()
        return await super().run(argv, **kwargs)


def _give_runner(server, interpreter: ScriptedInterpreter) -> None:
    """Give *server* the Ivy runner a save checks through, on *interpreter*."""
    server.ivy = IvyRunner(interpreter, lambda: RunWorkspace(None, None))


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


async def _background_work() -> None:
    """Wait for every task the events started, whatever became of it.

    A task one of these started is waited for too.
    """
    while background := asyncio.all_tasks() - {asyncio.current_task()}:
        await asyncio.gather(*background, return_exceptions=True)


def _tags(model: SemanticModel, path: str) -> list[str]:
    """Return the RFC tags of every row *model* holds for *path*, sorted."""
    return sorted(
        tag
        for node in model.get_nodes_in_file(path)
        for tag in getattr(node, "tags", ())
    )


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
        # Longer than the test runs: only a cancel ends the retry's wait.
        monkeypatch.setattr(pub_module, "_REINDEX_RETRY_DELAYS_S", (30.0,))
        indexer, script = _make_indexer()
        script.effects("own", TimeoutError("busy"), None)
        _server, handlers = _server_with(indexer)

        await _save(handlers)
        await _save(handlers)
        await _background_work()

        assert script.steps("own") == [1, 2]
        assert script.steps("whole") == [], "the pending retry ran after a newer save"

    @pytest.mark.asyncio
    async def test_a_close_leaves_the_retry_of_a_reindex(self, monkeypatch, caplog):
        """The retry brings the file's index rows, which a close does not end."""
        monkeypatch.setattr(pub_module, "_REINDEX_RETRY_DELAYS_S", (0.0, 0.0))
        indexer, script = _make_indexer()
        script.effects("own", TimeoutError("busy"))
        script.effects("whole", TimeoutError("busy"), None)
        entered, release = script.gate("whole")
        _server, handlers = _server_with(indexer)

        await _save(handlers)
        assert await asyncio.to_thread(entered.wait, 5)
        _event(handlers, lsp.TEXT_DOCUMENT_DID_CLOSE)
        release.set()
        with caplog.at_level(logging.INFO):
            await _background_work()

        assert script.steps("whole") == [1, 1]
        assert "landed on retry 2/2" in caplog.text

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
        server.workspace.text_documents = _open_as(doc, *uris)

    @staticmethod
    def _published_uris(server) -> list[str]:
        calls = server.text_document_publish_diagnostics.call_args_list
        return [call.args[0].uri for call in calls]

    @pytest.mark.asyncio
    async def test_a_retry_that_lands_republishes(self, monkeypatch):
        monkeypatch.setattr(pub_module, "_REINDEX_RETRY_DELAYS_S", (0.0,))
        monkeypatch.setattr(
            pub_module, "compute_diagnostics", lambda *a, **k: [make_diagnostic("late")]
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
        # What the server's ``initialize`` gives its loop: the publisher's
        # worker jobs take the event's context from the default executor.
        use_context_copying_default_executor(asyncio.get_running_loop())

        with call_context("notif-test-open"):
            await _open(handlers)
        await _until(lambda: script.steps("includers") == [1])

        assert script.call_ids == ["notif-test-open", "notif-test-open"]


# ===========================================================================
# 6. An unchanged open publishes from what the index already holds
# ===========================================================================


class TestAnUnchangedOpenCostsNoParse:
    """An open the index recognises as unchanged skips the re-index and the analysis."""

    @pytest.mark.asyncio
    async def test_an_unchanged_open_publishes_from_the_cached_parse(
        self, monkeypatch, caplog
    ):
        seen: dict = {}

        def compute(parser, _source, _filepath, _indexer, _model, parse_result):
            seen.update(parser=parser, parse_result=parse_result)
            return [make_diagnostic("from the cached parse")]

        monkeypatch.setattr(pub_module, "compute_diagnostics", compute)
        indexer, script = _make_indexer(includers=("/ws/includer.ivy",))
        cached_parse = MagicMock(success=True)
        indexer.check_unchanged_open.return_value = OpenCheck(cached_parse)
        server, handlers = _server_with(indexer)

        with caplog.at_level(logging.INFO):
            with call_context("notif-test-open"):
                await _open(handlers)
        await asyncio.sleep(0.05)

        assert script.calls == [], "an unchanged open re-indexed"
        indexer.next_reindex_generation.assert_not_called()
        assert seen == {"parser": None, "parse_result": cached_parse}
        server.text_document_publish_diagnostics.assert_called_once()
        ((message, data),) = _records(caplog, "open_unchanged")
        assert message == "Unchanged open: no re-index, no analysis"
        assert data["call_id"] == "notif-test-open"
        assert data["filepath"] == PATH

    @pytest.mark.asyncio
    async def test_an_unchanged_open_runs_no_analysis(self):
        indexer, _script = _make_indexer()
        indexer.check_unchanged_open.return_value = OpenCheck(MagicMock(success=True))
        server, handlers = _server_with(indexer)
        server.analysis_pipeline = MagicMock()

        await _open(handlers)

        server.analysis_pipeline.analyze.assert_not_called()

    @pytest.mark.asyncio
    async def test_an_open_that_fails_a_condition_takes_the_full_path(self, caplog):
        indexer, script = _make_indexer()
        indexer.check_unchanged_open.return_value = OpenCheck(None, "disk changed")
        _server, handlers = _server_with(indexer)

        with caplog.at_level(logging.DEBUG):
            await _open(handlers)

        assert script.steps("own") == [1]
        ((_message, data),) = _records(caplog, "open_full")
        assert data["failed"] == "disk changed"

    @pytest.mark.asyncio
    async def test_a_save_never_asks_whether_it_is_unchanged(self):
        indexer, script = _make_indexer()
        indexer.check_unchanged_open.return_value = OpenCheck(MagicMock(success=True))
        _server, handlers = _server_with(indexer)

        await _save(handlers)

        indexer.check_unchanged_open.assert_not_called()
        assert script.steps("own") == [1]

    @pytest.mark.asyncio
    async def test_an_unchanged_open_does_not_stop_a_pass_in_flight(self, caplog):
        indexer, script = _make_indexer(includers=("/ws/includer.ivy",))
        _server, handlers = _server_with(indexer)
        entered, release = script.gate("includers")

        with caplog.at_level(logging.INFO):
            await _save(handlers)
            await _until(entered.is_set)
            indexer.check_unchanged_open.return_value = OpenCheck(
                MagicMock(success=True)
            )
            await _open(handlers)
            release.set()
            await _until(lambda: len(_records(caplog, "includers")) == 2)

        assert indexer.next_reindex_generation.call_count == 1
        assert _records(caplog, "superseded") == []
        assert _records(caplog, "includers")[1][0] == "Includer pass completed"

    @pytest.mark.asyncio
    async def test_the_check_is_handed_the_reading_the_last_analysis_followed(self):
        indexer, _script = _make_indexer()
        indexer.reindex_clock.return_value = 41
        indexer.matches_indexed_content.return_value = True
        _server, handlers = _server_with(indexer)

        await _save(handlers)
        await _open(handlers)

        assert indexer.check_unchanged_open.call_args[0] == (PATH, SOURCE, 41)

    @pytest.mark.asyncio
    async def test_an_analysis_of_a_buffer_the_index_does_not_hold_is_not_on_record(
        self,
    ):
        indexer, _script = _make_indexer()
        indexer.reindex_clock.return_value = 41
        indexer.matches_indexed_content.return_value = False
        _server, handlers = _server_with(indexer)

        await _save(handlers)
        await _open(handlers)

        assert indexer.check_unchanged_open.call_args[0] == (PATH, SOURCE, None)

    @pytest.mark.asyncio
    async def test_a_failed_analysis_is_not_on_record(self):
        indexer, _script = _make_indexer()
        indexer.reindex_clock.return_value = 41
        indexer.matches_indexed_content.return_value = True
        server, handlers = _server_with(indexer)
        server.analysis_pipeline = MagicMock()
        server.analysis_pipeline.analyze.side_effect = RuntimeError("tier 2 exploded")

        await _save(handlers)
        await _open(handlers)

        assert indexer.check_unchanged_open.call_args[0] == (PATH, SOURCE, None)

    @pytest.mark.asyncio
    async def test_a_file_the_pipeline_no_longer_counts_as_analysed_is_not_on_record(
        self,
    ):
        indexer, _script = _make_indexer()
        indexer.reindex_clock.return_value = 41
        indexer.matches_indexed_content.return_value = True
        server, handlers = _server_with(indexer)
        server.analysis_pipeline = MagicMock()

        await _save(handlers)
        server.analysis_pipeline.is_file_analyzed.return_value = False
        await _open(handlers)

        assert indexer.check_unchanged_open.call_args[0] == (PATH, SOURCE, None)
        server.analysis_pipeline.is_file_analyzed.assert_called_with(PATH)


class TestAnUnchangedOpenTakesNoParserLock:
    """How often an open takes the parser lock, with a real parser and index."""

    @pytest.fixture
    def opened(self, tmp_path, monkeypatch):
        """A server over ``top``, which includes ``base``, with the lock counted."""
        root = os.path.realpath(tmp_path)
        base = os.path.join(root, "base.ivy")
        top = os.path.join(root, "top.ivy")
        with open(base, "w") as f:
            f.write("#lang ivy1.7\n\ntype cid\n")
        with open(top, "w") as f:
            f.write("#lang ivy1.7\n\ninclude base\n\ntype pkt\n")
        parser = IvyParserWrapper()
        indexer = WorkspaceIndexer(root, parser, IncludeResolver(root))
        indexer._fast_index_all_files()
        server = diagnostics_server()
        server.parser = parser
        server.indexer = indexer
        handlers, _ = diagnostics_handlers(server)
        return SimpleNamespace(
            server=server,
            handlers=handlers,
            indexer=indexer,
            sessions=count_parser_sessions(monkeypatch),
            base=base,
            top=top,
        )

    @staticmethod
    async def _open_counting(opened, path: str, text: str | None = None) -> int:
        """Open *path* and return how often the parser lock was taken for it.

        The count includes the background pass the open starts. The buffer is
        the file's disk content unless *text* is given.
        """
        if text is None:
            with open(path) as f:
                text = f.read()
        opened.server.workspace.get_text_document.return_value.source = text
        before = len(opened.sessions)
        await _open(opened.handlers, "file://" + path)
        background = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
        await asyncio.gather(*background)
        return len(opened.sessions) - before

    @pytest.mark.asyncio
    async def test_the_first_open_takes_the_parser_lock(self, opened):
        """The control: an open that must parse is seen by the counter."""
        assert await self._open_counting(opened, opened.top) > 0

    @pytest.mark.asyncio
    async def test_the_second_open_of_an_unchanged_file_takes_it_zero_times(
        self, opened
    ):
        await self._open_counting(opened, opened.top)

        assert await self._open_counting(opened, opened.top) == 0
        assert opened.server.text_document_publish_diagnostics.call_count == 2

    @pytest.mark.asyncio
    async def test_a_file_whose_cached_parse_is_gone_takes_the_full_path(self, opened):
        await self._open_counting(opened, opened.top)
        opened.indexer._cache.invalidate(opened.top)

        assert await self._open_counting(opened, opened.top) > 0

    @pytest.mark.asyncio
    async def test_a_changed_disk_takes_the_full_path(self, opened):
        await self._open_counting(opened, opened.top)
        kept = os.stat(opened.top)
        with open(opened.top, "w") as f:
            f.write("#lang ivy1.7\n\ninclude base\n\ntype frame\n")
        os.utime(opened.top, ns=(kept.st_atime_ns, kept.st_mtime_ns))

        assert await self._open_counting(opened, opened.top) > 0

    @pytest.mark.asyncio
    async def test_a_buffer_that_differs_from_disk_takes_the_full_path(self, opened):
        await self._open_counting(opened, opened.top)
        with open(opened.top) as f:
            typed = f.read() + "\ntype frame\n"

        assert await self._open_counting(opened, opened.top, typed) > 0

    @pytest.mark.asyncio
    async def test_an_include_reindexed_since_the_analysis_takes_the_full_path(
        self, opened
    ):
        await self._open_counting(opened, opened.top)
        await self._open_counting(opened, opened.base)

        assert await self._open_counting(opened, opened.top) > 0


# ===========================================================================
# 7. A save's deep diagnostics and a background republish compose
# ===========================================================================


class TestDeepDiagnosticsAndARepublishCompose:
    """Whichever of the two publishes last, the document ends with both lists.

    After a save the fast list is published, then two things land in either
    order: the deep diagnostics of the save, and the republish that follows the
    includer pass. The last publish must carry the refreshed fast list and the
    deep diagnostics together.
    """

    @staticmethod
    def _saved_document(monkeypatch, includers_gate: bool):
        """Return a server whose save runs a scripted deep check and republishes.

        The fast diagnostics read ``first`` for the save and ``fresh`` for the
        republish; the deep check reports ``deep`` once ``deep_may_land`` is set.
        """

        def compute(_parser, _source, _filepath, _indexer, _model, parse_result):
            return [make_diagnostic("fresh" if parse_result is not None else "first")]

        monkeypatch.setattr(pub_module, "compute_diagnostics", compute)
        monkeypatch.setattr(
            commands_helpers,
            "resolve_check_target",
            lambda _server, filepath, _source: filepath,
        )

        indexer, script = _make_indexer(includers=("/ws/includer.ivy",))
        indexer.indexed_parse.return_value = MagicMock(success=True)
        gate = script.gate("includers") if includers_gate else None
        server, handlers = _server_with(indexer)
        interpreter = _GatedInterpreter("saved.ivy:2: error: deep", ok=False)
        _give_runner(server, interpreter)
        doc = server.workspace.get_text_document.return_value
        doc.source = "#lang ivy1.7\nexport action send\n"
        server.workspace.text_documents = _open_as(doc, URI)
        return server, handlers, interpreter.may_finish, gate

    @staticmethod
    def _published(server) -> list[list[str]]:
        calls = server.text_document_publish_diagnostics.call_args_list
        return [[d.message for d in call.args[0].diagnostics] for call in calls]

    @pytest.mark.asyncio
    async def test_deep_diagnostics_that_land_after_a_republish_keep_its_list(
        self, monkeypatch
    ):
        server, handlers, deep_may_land, _gate = self._saved_document(
            monkeypatch, includers_gate=False
        )

        await _save(handlers)
        await _until(lambda: len(self._published(server)) == 2)
        deep_may_land.set()
        await _until(lambda: len(self._published(server)) == 3)

        assert self._published(server) == [["first"], ["fresh"], ["fresh", "deep"]]

    @pytest.mark.asyncio
    async def test_a_republish_that_lands_after_deep_diagnostics_keeps_them(
        self, monkeypatch
    ):
        server, handlers, deep_may_land, gate = self._saved_document(
            monkeypatch, includers_gate=True
        )
        assert gate is not None
        deep_may_land.set()

        await _save(handlers)
        await _until(lambda: len(self._published(server)) == 2)
        gate[1].set()
        await _until(lambda: len(self._published(server)) == 3)

        assert self._published(server) == [
            ["first"],
            ["first", "deep"],
            ["fresh", "deep"],
        ]


# ===========================================================================
# 8. An event whose own file was re-indexed parses that text once
# ===========================================================================


class TestTheReindexHandsItsParseToTheAnalysis:
    """The analysis is handed the parse the event's own re-index cached."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("fire", [_open, _save], ids=["open", "save"])
    async def test_a_landed_reindex_hands_the_indexed_parse(self, fire):
        indexer, _script = _make_indexer()
        cached = MagicMock(success=True)
        indexer.indexed_parse.return_value = cached
        server, handlers = _server_with(indexer)
        server.analysis_pipeline = MagicMock()

        await fire(handlers)

        indexer.indexed_parse.assert_called_with(PATH, SOURCE)
        assert server.analysis_pipeline.analyze.call_args.kwargs["parse_result"] is (
            cached
        )

    @pytest.mark.asyncio
    async def test_a_reindex_that_did_not_land_hands_no_parse(self):
        indexer, script = _make_indexer()
        script.effects("own", RuntimeError("indexer exploded"))
        indexer.indexed_parse.return_value = MagicMock(success=True)
        server, handlers = _server_with(indexer)
        server.analysis_pipeline = MagicMock()

        await _save(handlers)

        call = server.analysis_pipeline.analyze.call_args
        assert call.kwargs.get("parse_result") is None


class TestASaveCancelsThePendingChangeJob:
    """A save takes over from the change job its edit scheduled."""

    @staticmethod
    def _triggers(server) -> list[str]:
        return [c.args[2] for c in server.analysis_pipeline.analyze.call_args_list]

    @staticmethod
    async def _past_the_debounce() -> None:
        await asyncio.sleep(get_config().debounce_delay + 0.2)

    @pytest.mark.asyncio
    async def test_the_change_job_neither_analyses_nor_publishes(self):
        indexer, _script = _make_indexer()
        server, handlers = _server_with(indexer)
        server.analysis_pipeline = MagicMock()

        await _event(handlers, lsp.TEXT_DOCUMENT_DID_CHANGE)
        await _save(handlers)
        await self._past_the_debounce()

        assert self._triggers(server) == ["save"]
        # The change's immediate structural push, then the save's publish.
        assert server.text_document_publish_diagnostics.call_count == 2

    @pytest.mark.asyncio
    async def test_a_change_job_already_analysing_publishes_nothing(self):
        indexer, _script = _make_indexer()
        server, handlers = _server_with(indexer)
        server.analysis_pipeline = MagicMock()
        analysing, may_finish = threading.Event(), threading.Event()

        def analyze(source, filepath, trigger, **_kwargs):
            if trigger == "change":
                analysing.set()
                assert may_finish.wait(5), "the change job was never released"
            return None

        server.analysis_pipeline.analyze.side_effect = analyze

        await _event(handlers, lsp.TEXT_DOCUMENT_DID_CHANGE)
        await _until(analysing.is_set)
        await _save(handlers)
        may_finish.set()
        await asyncio.sleep(0.1)

        assert self._triggers(server) == ["change", "save"]
        assert server.text_document_publish_diagnostics.call_count == 2

    @pytest.mark.asyncio
    async def test_the_cancel_is_recorded_under_the_saves_call_id(self, caplog):
        indexer, _script = _make_indexer()
        _server, handlers = _server_with(indexer)

        with caplog.at_level(logging.INFO):
            await _event(handlers, lsp.TEXT_DOCUMENT_DID_CHANGE)
            with call_context("notif-test-save"):
                await _save(handlers)

        ((message, data),) = _records(caplog, "superseded")
        assert message == "Document event superseded"
        assert data["call_id"] == "notif-test-save"
        assert data["filepath"] == PATH
        assert data["step"] == "change job"
        assert data["generation"] is None

    @pytest.mark.asyncio
    async def test_a_save_with_no_pending_change_job_records_no_cancel(self, caplog):
        indexer, _script = _make_indexer()
        _server, handlers = _server_with(indexer)

        with caplog.at_level(logging.INFO):
            await _save(handlers)

        assert _records(caplog, "superseded") == []


class TestAnEventParsesItsOwnTextOnce:
    """With the real parser, index and pipeline: how often an event parses its file."""

    TEXT = "#lang ivy1.7\n\ntype pkt\n"

    @pytest.fixture
    def opened(self, tmp_path, monkeypatch):
        """A server over one real file, counting every parse of it."""
        root = os.path.realpath(tmp_path)
        path = os.path.join(root, "top.ivy")
        with open(path, "w") as f:
            f.write(self.TEXT)
        parser = IvyParserWrapper()
        indexer = WorkspaceIndexer(root, parser, IncludeResolver(root))
        indexer._fast_index_all_files()
        server = diagnostics_server()
        server.parser = parser
        server.indexer = indexer
        server.workspace_context = SimpleNamespace(unsaved_overlay=UnsavedOverlay())
        model = SemanticModel()
        server.analysis_pipeline = AnalysisPipeline(
            model=model,
            parser_adapter=parser,
            enrichment_adapter=NullAstEnrichmentAdapter(),
            compiler_adapter=NullCompilerAdapter(),
        )
        handlers, _ = diagnostics_handlers(server)
        parses: list[str] = []
        real_parse = parser.parse

        def counting_parse(source, filename="<string>", *args, **kwargs):
            if os.path.abspath(filename) == path:
                parses.append(source)
            return real_parse(source, filename, *args, **kwargs)

        monkeypatch.setattr(parser, "parse", counting_parse)
        return SimpleNamespace(
            server=server, handlers=handlers, path=path, parses=parses, model=model
        )

    @staticmethod
    async def _fire(opened, fire, text: str) -> None:
        """Fire *fire* on the file with *text* as its buffer, background included."""
        opened.server.workspace.get_text_document.return_value.source = text
        await fire(opened.handlers, "file://" + opened.path)
        background = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
        await asyncio.gather(*background)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("fire", [_open, _save], ids=["open", "save"])
    async def test_an_event_parses_its_text_once(self, opened, fire):
        await self._fire(opened, fire, self.TEXT)

        assert opened.parses == [self.TEXT]

    @pytest.mark.asyncio
    async def test_a_buffer_that_differs_from_the_disk_is_parsed_again(self, opened):
        typed = self.TEXT + "\ntype frame\n"

        await self._fire(opened, _save, typed)

        assert opened.parses == [self.TEXT, typed]

    @pytest.mark.asyncio
    async def test_a_crlf_buffer_is_parsed_again(self, opened):
        crlf = self.TEXT.replace("\n", "\r\n")
        with open(opened.path, "w", newline="") as f:
            f.write(crlf)

        await self._fire(opened, _save, crlf)

        assert len(opened.parses) == 2
        assert opened.parses[-1] == crlf

    @pytest.mark.asyncio
    async def test_a_broken_save_publishes_its_syntax_error_from_one_parse(
        self, opened
    ):
        broken = self.TEXT + "action (\n"
        with open(opened.path, "w") as f:
            f.write(broken)

        await self._fire(opened, _save, broken)

        assert opened.parses == [broken]
        published = opened.server.text_document_publish_diagnostics.call_args_list
        errors = [
            d
            for call in published
            for d in call.args[0].diagnostics
            if d.source == "ivy" and d.severity == lsp.DiagnosticSeverity.Error
        ]
        assert errors, "the save published no syntax error"

    @pytest.mark.asyncio
    async def test_a_reopen_after_a_discarded_edit_keeps_the_disk_texts_rows(
        self, opened
    ):
        typed = self.TEXT + "type frame # [rfc9000:12.4]\n"
        uri = "file://" + opened.path
        await self._fire(opened, _open, self.TEXT)
        opened.server.workspace.get_text_document.return_value.source = typed
        await _event(opened.handlers, lsp.TEXT_DOCUMENT_DID_CHANGE, uri)
        await _until(lambda: _tags(opened.model, opened.path) == ["rfc9000:12.4"])

        _event(opened.handlers, lsp.TEXT_DOCUMENT_DID_CLOSE, uri)
        await _background_work()
        await self._fire(opened, _open, self.TEXT)

        assert _tags(opened.model, opened.path) == []
        # The close analysed the disk text from the parse the index holds.
        assert opened.parses == [self.TEXT, typed]


# ===========================================================================
# 9. Content the index last read starts no includer pass
# ===========================================================================


class TestUnchangedContentStartsNoIncluderPass:
    """An event whose own file holds what the index last read leaves its includers be.

    The includers are not re-indexed; the open ones are published again from
    the parses they already have.
    """

    @staticmethod
    def _published_uris(server) -> list[str]:
        calls = server.text_document_publish_diagnostics.call_args_list
        return [call.args[0].uri for call in calls]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("fire", [_open, _save], ids=["open", "save"])
    async def test_an_event_of_unchanged_content_starts_no_includer_pass(
        self, fire, caplog
    ):
        indexer, script = _make_indexer(includers=("/ws/includer.ivy",))
        script.unchanged = True
        _server, handlers = _server_with(indexer)

        with caplog.at_level(logging.INFO):
            await fire(handlers)
            await _until(lambda: _records(caplog, "includers"))
            await asyncio.sleep(0.05)

        assert script.steps("includers") == []
        assert script.steps("whole") == []

    @pytest.mark.asyncio
    async def test_the_skipped_pass_is_recorded(self, caplog):
        indexer, script = _make_indexer(includers=("/ws/includer.ivy",))
        script.unchanged = True
        _server, handlers = _server_with(indexer)

        with caplog.at_level(logging.INFO):
            with call_context("notif-test-save"):
                await _save(handlers)
            await _until(lambda: _records(caplog, "includers"))

        [(message, data)] = _records(caplog, "includers")
        assert message == "Includer pass skipped"
        assert data["filepath"] == PATH
        assert data["generation"] == 1
        assert data["reason"] == "the content is what the index last read"
        assert data["call_id"] == "notif-test-save"

    @pytest.mark.asyncio
    async def test_the_open_includers_are_published_again(self, monkeypatch):
        monkeypatch.setattr(pub_module, "compute_diagnostics", lambda *a, **k: [])
        includer_uri = "file:///ws/includer.ivy"
        indexer, script = _make_indexer(includers=("/ws/includer.ivy",))
        script.unchanged = True
        indexer.indexed_parse.return_value = MagicMock(success=True)
        server, handlers = _server_with(indexer)
        doc = server.workspace.get_text_document.return_value
        server.workspace.text_documents = _open_as(
            doc, URI, includer_uri, "file:///ws/unrelated.ivy"
        )

        await _save(handlers)
        await _until(lambda: len(self._published_uris(server)) == 2)
        await asyncio.sleep(0.05)

        assert self._published_uris(server) == [URI, includer_uri]
        indexer.include_graph.get_transitive_included_by.assert_called_with(PATH)

    @pytest.mark.asyncio
    async def test_an_event_overtaken_after_its_reindex_landed_skips_nothing(
        self, caplog, monkeypatch
    ):
        entered, release = threading.Event(), threading.Event()
        computed: list[str] = []

        def compute(*_args, **_kwargs):
            computed.append("diagnostics")
            if len(computed) == 1:
                entered.set()
                assert release.wait(5), "the gate was never released"
            return []

        monkeypatch.setattr(pub_module, "compute_diagnostics", compute)
        indexer, script = _make_indexer(includers=("/ws/includer.ivy",))
        script.unchanged = True
        _server, handlers = _server_with(indexer)

        with caplog.at_level(logging.INFO):
            older = asyncio.ensure_future(_save(handlers))
            await _until(entered.is_set)
            await _save(handlers)
            release.set()
            await older
            await _until(lambda: _records(caplog, "includers"))
            await asyncio.sleep(0.05)

        assert script.steps("own") == [1, 2]
        [(_message, data)] = _records(caplog, "includers")
        assert data["generation"] == 2


class TestAnIncluderPassFollowsTheDisk:
    """With the real parser and a real index: which events start the includer pass."""

    @pytest.fixture
    def indexed(self, tmp_path):
        """A server over ``top``, which includes ``base``, after the fast index."""
        root = os.path.realpath(tmp_path)
        base = os.path.join(root, "base.ivy")
        top = os.path.join(root, "top.ivy")
        with open(base, "w") as f:
            f.write("#lang ivy1.7\n\ntype cid\n")
        with open(top, "w") as f:
            f.write("#lang ivy1.7\n\ninclude base\n\ntype pkt\n")
        parser = IvyParserWrapper()
        indexer = WorkspaceIndexer(root, parser, IncludeResolver(root))
        indexer._fast_index_all_files()
        server = diagnostics_server()
        server.parser = parser
        server.indexer = indexer
        handlers, _ = diagnostics_handlers(server)
        return SimpleNamespace(
            server=server, handlers=handlers, root=root, base=base, top=top
        )

    @staticmethod
    async def _fire(indexed, fire, path: str) -> None:
        """Fire *fire* on *path*, its disk content as buffer, background included."""
        with open(path) as f:
            indexed.server.workspace.get_text_document.return_value.source = f.read()
        await fire(indexed.handlers, "file://" + path)
        background = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
        await asyncio.gather(*background)

    @staticmethod
    def _passes(caplog) -> list[str]:
        """The message of each ``includers`` record, in order."""
        return [message for message, _data in _records(caplog, "includers")]

    @pytest.mark.asyncio
    async def test_an_open_of_what_the_fast_index_read_starts_no_pass(
        self, indexed, caplog
    ):
        with caplog.at_level(logging.INFO):
            await self._fire(indexed, _open, indexed.base)

        assert self._passes(caplog) == ["Includer pass skipped"]

    @pytest.mark.asyncio
    async def test_an_open_after_the_disk_changed_starts_the_pass(
        self, indexed, caplog
    ):
        with open(indexed.base, "a") as f:
            f.write("type frame\n")

        with caplog.at_level(logging.INFO):
            await self._fire(indexed, _open, indexed.base)

        assert self._passes(caplog)[0] == "Includer pass started"

    @pytest.mark.asyncio
    async def test_an_open_of_a_file_never_read_starts_the_pass(self, indexed, caplog):
        late = os.path.join(indexed.root, "late.ivy")
        with open(late, "w") as f:
            f.write("#lang ivy1.7\n\ntype late\n")

        with caplog.at_level(logging.INFO):
            await self._fire(indexed, _open, late)

        assert self._passes(caplog)[0] == "Includer pass started"

    @pytest.mark.asyncio
    async def test_a_save_of_unchanged_bytes_starts_no_pass(self, indexed, caplog):
        await self._fire(indexed, _open, indexed.base)
        caplog.clear()

        with caplog.at_level(logging.INFO):
            await self._fire(indexed, _save, indexed.base)

        assert self._passes(caplog) == ["Includer pass skipped"]

    @pytest.mark.asyncio
    async def test_a_save_that_changed_the_bytes_starts_the_pass(self, indexed, caplog):
        await self._fire(indexed, _open, indexed.base)
        with open(indexed.base, "a") as f:
            f.write("type frame\n")
        caplog.clear()

        with caplog.at_level(logging.INFO):
            await self._fire(indexed, _save, indexed.base)

        assert self._passes(caplog)[0] == "Includer pass started"

    @staticmethod
    def _show(indexed, *paths: str) -> None:
        """Make *paths* the open documents, each with its disk content as its buffer."""
        docs = {}
        for path in paths:
            with open(path) as f:
                uri = "file://" + path
                docs[uri] = SimpleNamespace(source=f.read(), version=1, uri=uri)
        workspace = indexed.server.workspace
        workspace.get_text_document.side_effect = docs.__getitem__
        workspace.text_documents = docs

    @staticmethod
    def _hold_the_includer_step(indexed, monkeypatch):
        """Make the next includer step wait; returns (entered, release)."""
        entered, release = threading.Event(), threading.Event()
        step = indexed.server.indexer.reindex_includers

        def held(path: str, generation: int) -> ReindexPass:
            if not entered.is_set():
                entered.set()
                assert release.wait(5), "the includer step was never released"
            return step(path, generation)

        monkeypatch.setattr(indexed.server.indexer, "reindex_includers", held)
        return entered, release

    @pytest.mark.asyncio
    @pytest.mark.parametrize("retried", [False, True], ids=["pass", "retry"])
    async def test_a_second_unchanged_save_still_refreshes_the_open_includer(
        self, indexed, caplog, monkeypatch, retried
    ):
        """The first save's includer step is overtaken before it reads ``top``.

        That step runs in the save's includer pass or, when the save's own
        re-index lost the parser lock, in the retry.
        """
        base, top = "file://" + indexed.base, "file://" + indexed.top
        indexer = indexed.server.indexer
        self._show(indexed, indexed.base, indexed.top)
        for uri in (base, top):
            await _open(indexed.handlers, uri)
            await _background_work()
        with open(indexed.base, "a") as f:
            f.write("type frame\n")
        self._show(indexed, indexed.base, indexed.top)
        entered, release = self._hold_the_includer_step(indexed, monkeypatch)
        if retried:
            monkeypatch.setattr(pub_module, "_REINDEX_RETRY_DELAYS_S", (0.0,))
            own, lost = indexer.reindex_own_file, []

            def own_step(path: str, generation: int) -> ReindexPass:
                if not lost:
                    lost.append(path)
                    raise TimeoutError("busy")
                return own(path, generation)

            monkeypatch.setattr(indexer, "reindex_own_file", own_step)
        published = indexed.server.text_document_publish_diagnostics
        newest = indexer.next_reindex_generation
        started: list[int] = []
        monkeypatch.setattr(
            indexer,
            "next_reindex_generation",
            lambda path: started.append(newest(path)) or started[-1],
        )

        await _save(indexed.handlers, base)
        await _until(entered.is_set)
        published.reset_mock()
        second = asyncio.ensure_future(_save(indexed.handlers, base))
        await _until(lambda: len(started) == 2)
        release.set()
        await second
        await _background_work()

        assert top in [call.args[0].uri for call in published.call_args_list]
        published.reset_mock()
        caplog.clear()
        with caplog.at_level(logging.INFO):
            await _save(indexed.handlers, base)
            await _background_work()
        assert self._passes(caplog) == ["Includer pass skipped"]
        assert top in [call.args[0].uri for call in published.call_args_list]


class TestAnOwedIncluderPassOutlivesItsEvent:
    """A change's includer pass runs, or a later event of the file runs it.

    The later event does so even when it finds the file unchanged: until the
    pass has run, the includers have not been read since the change.
    """

    @pytest.mark.asyncio
    async def test_a_save_overtaken_before_its_pass_starts_leaves_it_to_the_next(
        self, monkeypatch
    ):
        entered, release = threading.Event(), threading.Event()

        def compute(*_args, **_kwargs):
            if not entered.is_set():
                entered.set()
                assert release.wait(5), "the gate was never released"
            return []

        monkeypatch.setattr(pub_module, "compute_diagnostics", compute)
        indexer, script = _make_indexer(includers=("/ws/includer.ivy",))
        _server, handlers = _server_with(indexer)

        older = asyncio.ensure_future(_save(handlers))
        await _until(entered.is_set)
        script.unchanged = True
        await _save(handlers)
        release.set()
        await older
        await _background_work()

        assert script.steps("includers") == [2]
        await _save(handlers)
        await _background_work()
        assert script.steps("includers") == [2], "the pass has run: none is owed"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("step", ["own", "includers"])
    async def test_a_step_that_fails_leaves_the_pass_to_the_next_event(self, step):
        """The own-file step may fail after it has written the changed content."""
        indexer, script = _make_indexer(includers=("/ws/includer.ivy",))
        script.effects(step, RuntimeError("exploded"), None)
        _server, handlers = _server_with(indexer)
        await _save(handlers)
        await _background_work()
        script.unchanged = True

        await _save(handlers)
        await _background_work()

        assert script.steps("includers")[-1] == 2

    @pytest.fixture
    def new_file(self, tmp_path) -> str:
        """The path of a new file that is on disk."""
        path = tmp_path / "new.ivy"
        path.write_text(SOURCE)
        return str(path)

    @pytest.mark.asyncio
    async def test_a_retry_that_lands_leaves_no_pass_owed(self, new_file, monkeypatch):
        """It re-indexes the includers too."""
        monkeypatch.setattr(pub_module, "_REINDEX_RETRY_DELAYS_S", (0.0,))
        indexer, script = _make_indexer(includers=("/ws/includer.ivy",))
        script.effects("own", TimeoutError("busy"), None)
        _server, handlers = _server_with(indexer)
        await _save(handlers, "file://" + new_file)
        await _background_work()
        assert script.steps("whole") == [1]
        script.unchanged = True

        await _save(handlers, "file://" + new_file)
        await _background_work()

        assert script.steps("includers") == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("by_name", [(), ("/ws/includer.ivy",)])
    async def test_a_files_arrival_leaves_no_pass_owed(self, by_name):
        """Its includers are found by name and read; or there is none to read."""
        indexer, script = _make_indexer(includers=by_name)
        indexer.resolver.folders_moved.side_effect = [True, False]
        indexer.resolver.refresh_if_moved.return_value = DiskRefresh(
            added=frozenset({PATH}), removed=frozenset()
        )
        indexer.includers_by_name.return_value = list(by_name)
        indexer.reindex_named.return_value = ReindexPass(False, written=by_name)
        _server, handlers = _server_with(indexer)
        await _open(handlers)
        await _background_work()
        indexer.includers_by_name.assert_called_once_with(PATH)
        script.unchanged = True

        await _save(handlers)
        await _background_work()

        assert script.steps("own") == [1, 2]
        assert script.steps("includers") == []
        indexer.includers_by_name.assert_called_once_with(PATH)

    @staticmethod
    def _just_appeared(
        named: list[str], path: str = PATH
    ) -> tuple[MagicMock, _IndexerScript]:
        """Return an indexer whose next look at the disk finds *path* added.

        *named* are the files that include it by name; the include graph knows
        of none.
        """
        indexer, script = _make_indexer()
        indexer.resolver.folders_moved.side_effect = itertools.chain(
            [True], itertools.repeat(False)
        )
        indexer.resolver.refresh_if_moved.return_value = DiskRefresh(
            added=frozenset({path}), removed=frozenset()
        )
        indexer.includers_by_name.return_value = named
        indexer.reindex_named.side_effect = lambda path, _named, generation: (
            script.whole(path, generation)
        )
        return indexer, script

    @staticmethod
    def _begun(indexer: MagicMock, script: _IndexerScript) -> list[asyncio.Event]:
        """Return three events: the n-th is set once the n-th save has begun."""
        begun = [asyncio.Event() for _ in range(3)]

        def next_generation(path: str) -> int:
            generation = script.next_generation(path)
            begun[generation - 1].set()
            return generation

        indexer.next_reindex_generation.side_effect = next_generation
        return begun

    @staticmethod
    def _passes_by_name(indexer: MagicMock) -> list[tuple[list[str], int]]:
        """Return the files and the generation of each pass by name, in order."""
        return [call.args[1:] for call in indexer.reindex_named.call_args_list]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("step", ["own", "whole"])
    async def test_a_save_that_overtakes_an_arrival_finds_the_includers_by_name(
        self, step
    ):
        """The first save is overtaken in its own re-index, or in its pass."""
        named = ["/ws/includer.ivy"]
        indexer, script = self._just_appeared(named)
        entered, release = script.gate(step)
        begun = self._begun(indexer, script)
        _server, handlers = _server_with(indexer)

        first = asyncio.ensure_future(_save(handlers))
        assert await asyncio.to_thread(entered.wait, 5)
        second = asyncio.ensure_future(_save(handlers))
        await asyncio.wait_for(begun[1].wait(), 5)
        release.set()
        await asyncio.gather(first, second)
        await _background_work()

        assert self._passes_by_name(indexer)[-1] == (named, 2)
        script.unchanged = True
        indexer.reindex_named.reset_mock()
        await _save(handlers)
        await _background_work()
        assert self._passes_by_name(indexer) == [], "the pass has run: none is owed"
        assert script.steps("includers") == []

    @pytest.mark.asyncio
    async def test_an_arrival_dropped_before_its_reindex_leaves_its_pass_owed(self):
        """An older save holds the lock while the arrival and a newer save wait."""
        named = ["/ws/includer.ivy"]
        indexer, script = self._just_appeared(named)
        indexer.resolver.folders_moved.side_effect = [False, True, False]
        entered, release = script.gate("own")
        begun = self._begun(indexer, script)
        _server, handlers = _server_with(indexer)

        older = asyncio.ensure_future(_save(handlers))
        assert await asyncio.to_thread(entered.wait, 5)
        arrival = asyncio.ensure_future(_save(handlers))
        await asyncio.wait_for(begun[1].wait(), 5)
        newer = asyncio.ensure_future(_save(handlers))
        await asyncio.wait_for(begun[2].wait(), 5)
        release.set()
        await asyncio.gather(older, arrival, newer)
        await _background_work()

        assert script.steps("own") == [1, 3]
        assert self._passes_by_name(indexer) == [(named, 3)]

    @pytest.mark.asyncio
    async def test_a_save_that_overtakes_an_unopened_arrival_searches_by_name(
        self, new_file
    ):
        """No document shows the new file while its arrival is re-indexed."""
        named = ["/ws/includer.ivy"]
        indexer, script = self._just_appeared(named, new_file)
        indexer.resolver.folders_moved.side_effect = itertools.repeat(False)
        entered, release = script.gate("own")
        begun = self._begun(indexer, script)
        server, handlers = _server_with(indexer)

        loop = asyncio.get_running_loop()
        server.reindex_after_disk_refresh([new_file], [], [], loop)
        assert await asyncio.to_thread(entered.wait, 5)
        save = asyncio.ensure_future(_save(handlers, "file://" + new_file))
        await asyncio.wait_for(begun[1].wait(), 5)
        release.set()
        await save
        await _background_work()

        assert script.steps("own") == [1, 2]
        assert self._passes_by_name(indexer) == [(named, 2)]

    @pytest.mark.asyncio
    async def test_a_file_gone_at_its_arrival_still_owes_its_pass_by_name(
        self, new_file
    ):
        """It is back before a look at the folders finds that it went."""
        named = ["/ws/includer.ivy"]
        indexer, script = self._just_appeared(named, new_file)
        indexer.resolver.folders_moved.side_effect = itertools.repeat(False)
        server, handlers = _server_with(indexer)
        os.unlink(new_file)
        loop = asyncio.get_running_loop()
        server.reindex_after_disk_refresh([new_file], [], [], loop)
        await _background_work()
        with open(new_file, "w") as f:
            f.write(SOURCE)

        await _open(handlers, "file://" + new_file)
        await _background_work()

        assert self._passes_by_name(indexer)[-1][0] == named
        assert script.steps("includers") == []

    @pytest.mark.asyncio
    async def test_a_pass_by_name_that_loses_the_parser_lock_is_retried(
        self, new_file, monkeypatch
    ):
        """No event is needed, and once a retry has landed no pass is owed."""
        monkeypatch.setattr(pub_module, "_REINDEX_RETRY_DELAYS_S", (0.0, 0.0, 0.0))
        named = ["/ws/includer.ivy"]
        indexer, script = self._just_appeared(named, new_file)
        script.effects("whole", TimeoutError("busy"), TimeoutError("busy"), None)
        _server, handlers = _server_with(indexer)

        await _save(handlers, "file://" + new_file)
        await _background_work()

        assert self._passes_by_name(indexer) == [(named, 1)] * 3
        indexer.reindex_file_with_dependents.assert_not_called()
        script.unchanged = True
        await _save(handlers, "file://" + new_file)
        await _background_work()
        assert self._passes_by_name(indexer) == [(named, 1)] * 3

    @pytest.mark.asyncio
    async def test_a_pass_by_name_whose_retries_all_lose_the_lock_stays_owed(
        self, new_file, monkeypatch, caplog
    ):
        """The next save runs it again, though it finds the file unchanged."""
        monkeypatch.setattr(pub_module, "_REINDEX_RETRY_DELAYS_S", (0.0, 0.0, 0.0))
        named = ["/ws/includer.ivy"]
        indexer, script = self._just_appeared(named, new_file)
        script.effects("whole", *[TimeoutError("busy")] * 4, None)
        _server, handlers = _server_with(indexer)
        with caplog.at_level(logging.WARNING):
            await _save(handlers, "file://" + new_file)
            await _background_work()
        assert self._passes_by_name(indexer) == [(named, 1)] * 4
        assert f"includer pass of {new_file} abandoned after 3 retries" in caplog.text
        script.unchanged = True

        await _save(handlers, "file://" + new_file)
        await _background_work()

        assert self._passes_by_name(indexer) == [(named, 1)] * 4 + [(named, 2)]
        assert script.steps("includers") == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("lost", [0, 1], ids=["first-pass", "retry"])
    async def test_a_pass_by_name_that_fails_otherwise_is_not_retried(
        self, new_file, monkeypatch, lost
    ):
        monkeypatch.setattr(pub_module, "_REINDEX_RETRY_DELAYS_S", (0.0, 0.0, 0.0))
        named = ["/ws/includer.ivy"]
        indexer, script = self._just_appeared(named, new_file)
        busy = [TimeoutError("busy")] * lost
        script.effects("whole", *busy, RuntimeError("exploded"))
        _server, handlers = _server_with(indexer)

        await _save(handlers, "file://" + new_file)
        await _background_work()

        assert self._passes_by_name(indexer) == [(named, 1)] * (lost + 1)

    @pytest.mark.asyncio
    async def test_a_retry_that_lands_starts_the_pass_by_name_owed(
        self, new_file, monkeypatch
    ):
        """The retry finds includers in the include graph, which has none of these."""
        monkeypatch.setattr(pub_module, "_REINDEX_RETRY_DELAYS_S", (0.0,))
        named = ["/ws/includer.ivy"]
        indexer, script = self._just_appeared(named, new_file)
        script.effects("own", TimeoutError("busy"), None)
        _server, handlers = _server_with(indexer)

        await _save(handlers, "file://" + new_file)
        await _background_work()

        indexer.reindex_file_with_dependents.assert_called_once_with(new_file, 1)
        assert self._passes_by_name(indexer) == [(named, 1)]
        script.unchanged = True
        await _save(handlers, "file://" + new_file)
        await _background_work()
        assert self._passes_by_name(indexer) == [(named, 1)]

    @pytest.mark.asyncio
    async def test_a_pass_by_name_a_landed_retry_starts_is_retried_too(
        self, new_file, monkeypatch
    ):
        """The file's own re-index loses the lock, then so does the pass it owes."""
        monkeypatch.setattr(pub_module, "_REINDEX_RETRY_DELAYS_S", (0.0,))
        named = ["/ws/includer.ivy"]
        indexer, script = self._just_appeared(named, new_file)
        script.effects("own", TimeoutError("busy"), None)
        # The first is the retry of the own re-index, the others are the passes.
        script.effects("whole", None, TimeoutError("busy"), None)
        _server, handlers = _server_with(indexer)

        await _save(handlers, "file://" + new_file)
        await _background_work()

        indexer.reindex_file_with_dependents.assert_called_once_with(new_file, 1)
        assert self._passes_by_name(indexer) == [(named, 1)] * 2

    @pytest.mark.asyncio
    @pytest.mark.parametrize("step", ["own", "named"])
    async def test_a_file_deleted_while_a_retry_waits_gets_no_pass_by_name(
        self, new_file, monkeypatch, step
    ):
        """No event says so: nothing the index knows of included the file."""
        monkeypatch.setattr(pub_module, "_REINDEX_RETRY_DELAYS_S", (0.0, 0.0))
        indexer, _script = self._just_appeared(["/ws/includer.ivy"], new_file)

        def lose_the_lock(*_args) -> ReindexPass:
            os.unlink(new_file)
            raise TimeoutError("busy")

        routine = {"own": "reindex_own_file", "named": "reindex_named"}[step]
        getattr(indexer, routine).side_effect = lose_the_lock
        _server, handlers = _server_with(indexer)

        await _save(handlers, "file://" + new_file)
        await _background_work()

        before_the_wait = 0 if step == "own" else 1
        assert indexer.includers_by_name.call_count == before_the_wait
        assert indexer.reindex_named.call_count == before_the_wait

    @pytest.mark.asyncio
    async def test_a_newer_save_takes_over_from_a_retry_that_waits(
        self, new_file, monkeypatch, caplog
    ):
        monkeypatch.setattr(pub_module, "_REINDEX_RETRY_DELAYS_S", (30.0,))
        named = ["/ws/includer.ivy"]
        indexer, script = self._just_appeared(named, new_file)
        script.effects("whole", TimeoutError("busy"), None)
        _server, handlers = _server_with(indexer)
        with caplog.at_level(logging.WARNING):
            await _save(handlers, "file://" + new_file)
            await _until(lambda: "retrying in the background" in caplog.text)

        await _save(handlers, "file://" + new_file)
        await _until(lambda: len(asyncio.all_tasks()) == 1)

        assert self._passes_by_name(indexer) == [(named, 1), (named, 2)]

    @pytest.mark.asyncio
    async def test_an_overtaken_pass_by_name_that_loses_the_lock_starts_no_retry(
        self, new_file, monkeypatch
    ):
        monkeypatch.setattr(pub_module, "_REINDEX_RETRY_DELAYS_S", (30.0,))
        named = ["/ws/includer.ivy"]
        indexer, script = self._just_appeared(named, new_file)
        script.effects("whole", TimeoutError("busy"), None)
        entered, release = script.gate("whole")
        begun = self._begun(indexer, script)
        _server, handlers = _server_with(indexer)

        await _save(handlers, "file://" + new_file)
        assert await asyncio.to_thread(entered.wait, 5)
        newer = asyncio.ensure_future(_save(handlers, "file://" + new_file))
        await asyncio.wait_for(begun[1].wait(), 5)
        release.set()
        await newer
        await _until(lambda: len(asyncio.all_tasks()) == 1)

        assert self._passes_by_name(indexer) == [(named, 1), (named, 2)]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "effects, passes, abandoned",
        [
            ([TimeoutError("busy"), TimeoutError("busy"), None], 3, False),
            ([TimeoutError("busy")], 3, True),
            ([TimeoutError("busy"), RuntimeError("exploded")], 2, False),
        ],
        ids=["lands", "gives-up", "fails"],
    )
    async def test_a_removals_pass_that_loses_the_lock_is_retried(
        self, monkeypatch, caplog, effects, passes, abandoned
    ):
        """Each attempt reads the files that included the gone one: no search."""
        monkeypatch.setattr(pub_module, "_REINDEX_RETRY_DELAYS_S", (0.0, 0.0))
        had = ["/ws/old_includer.ivy"]
        indexer, script = self._just_appeared([])
        script.effects("whole", *effects)
        server, _handlers = _server_with(indexer)

        loop = asyncio.get_running_loop()
        with caplog.at_level(logging.WARNING):
            server.reindex_after_disk_refresh([], [PATH], had, loop)
            await _background_work()

        assert self._passes_by_name(indexer) == [(had, 1)] * passes
        indexer.includers_by_name.assert_not_called()
        gave_up = f"includer pass of {PATH} abandoned after 2 retries"
        assert (gave_up in caplog.text) == abandoned

    @pytest.mark.asyncio
    async def test_the_retry_of_a_removals_pass_ends_when_the_file_is_back(
        self, new_file, monkeypatch, caplog
    ):
        monkeypatch.setattr(pub_module, "_REINDEX_RETRY_DELAYS_S", (30.0,))
        named, had = ["/ws/includer.ivy"], ["/ws/old_includer.ivy"]
        indexer, script = self._just_appeared(named, new_file)
        script.effects("whole", TimeoutError("busy"), None)
        server, _handlers = _server_with(indexer)
        loop = asyncio.get_running_loop()
        with caplog.at_level(logging.WARNING):
            server.reindex_after_disk_refresh([], [new_file], had, loop)
            await _until(lambda: "retrying in the background" in caplog.text)

        server.reindex_after_disk_refresh([new_file], [], [], loop)
        await _until(lambda: len(asyncio.all_tasks()) == 1)

        assert self._passes_by_name(indexer) == [(had, 1), (named, 2)]

    @pytest.mark.asyncio
    async def test_the_retry_for_two_files_that_went_ends_when_both_are_back(
        self, new_file, tmp_path, monkeypatch, caplog
    ):
        """It goes on for the second when only the first is back."""
        monkeypatch.setattr(pub_module, "_REINDEX_RETRY_DELAYS_S", (30.0,))
        second = tmp_path / "second.ivy"
        second.write_text(SOURCE)
        named, had = ["/ws/includer.ivy"], ["/ws/old_includer.ivy"]
        indexer, script = self._just_appeared(named, new_file)
        script.effects("whole", TimeoutError("busy"), None)
        server, _handlers = _server_with(indexer)
        loop = asyncio.get_running_loop()
        gone = [new_file, str(second)]
        with caplog.at_level(logging.WARNING):
            server.reindex_after_disk_refresh([], gone, had, loop)
            await _until(lambda: "retrying in the background" in caplog.text)
            await _until(lambda: len(asyncio.all_tasks()) == 2)

        server.reindex_after_disk_refresh([new_file], [], [], loop)
        await _until(lambda: len(self._passes_by_name(indexer)) == 2)
        await _until(lambda: len(asyncio.all_tasks()) == 2)
        server.reindex_after_disk_refresh([str(second)], [], [], loop)
        await _until(lambda: len(asyncio.all_tasks()) == 1)

        assert self._passes_by_name(indexer) == [(had, 1), (named, 2), (named, 2)]

    @pytest.mark.asyncio
    async def test_a_removals_pass_does_not_stop_another_gone_files_running_save(
        self, new_file
    ):
        indexer, script = self._just_appeared([])
        indexer.resolver.folders_moved.side_effect = itertools.repeat(False)
        entered, release = script.gate("own")
        server, handlers = _server_with(indexer)
        save = asyncio.ensure_future(_save(handlers))
        assert await asyncio.to_thread(entered.wait, 5)

        had, loop = ["/ws/old_includer.ivy"], asyncio.get_running_loop()
        server.reindex_after_disk_refresh([], [new_file, PATH], had, loop)
        await _until(lambda: len(script.steps("whole")) == 1)
        release.set()
        await save
        await _background_work()

        assert script.steps("own") == [1]
        assert server.text_document_publish_diagnostics.call_count >= 1

    @pytest.mark.asyncio
    async def test_a_removals_pass_ends_the_retries_of_an_older_pass_by_name(
        self, new_file, monkeypatch
    ):
        """The retry has run once and waits again when the removal's pass starts."""
        monkeypatch.setattr(pub_module, "_REINDEX_RETRY_DELAYS_S", (0.0, 0.0))
        named, had = ["/ws/includer.ivy"], ["/ws/old_includer.ivy"]
        indexer, script = self._just_appeared(named, new_file)
        busy = TimeoutError("busy")
        script.effects("whole", busy, busy, None)
        _entered, go_on = script.gate("whole")
        retrying, release = script.gate("whole")
        go_on.set()
        begun = self._begun(indexer, script)
        server, handlers = _server_with(indexer)

        await _save(handlers, "file://" + new_file)
        assert await asyncio.to_thread(retrying.wait, 5)
        loop = asyncio.get_running_loop()
        server.reindex_after_disk_refresh([], [new_file], had, loop)
        await asyncio.wait_for(begun[1].wait(), 5)
        release.set()
        await _background_work()

        assert self._passes_by_name(indexer) == [(named, 1), (named, 1), (had, 2)]
        assert indexer.includers_by_name.call_count == 2, "it searched for nothing"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "own, whole",
        [
            ([None], [RuntimeError("exploded"), None]),
            ([None], [TimeoutError("busy"), TimeoutError("busy"), None]),
            ([TimeoutError("busy"), None], [TimeoutError("busy"), None]),
        ],
        ids=["pass-fails", "pass-gives-up", "own-reindex-gives-up"],
    )
    async def test_an_open_of_the_unchanged_file_runs_the_pass_by_name_owed(
        self, new_file, monkeypatch, caplog, own, whole
    ):
        """It takes the full path for it once: the next open finds none owed."""
        monkeypatch.setattr(pub_module, "_REINDEX_RETRY_DELAYS_S", (0.0,))
        named = ["/ws/includer.ivy"]
        indexer, script = self._just_appeared(named, new_file)
        script.effects("own", *own)
        script.effects("whole", *whole)
        indexer.check_unchanged_open.return_value = OpenCheck(MagicMock(success=True))
        _server, handlers = _server_with(indexer)
        await _save(handlers, "file://" + new_file)
        await _background_work()
        indexer.reindex_named.reset_mock()
        script.unchanged = True

        with caplog.at_level(logging.DEBUG):
            for _ in range(2):
                await _open(handlers, "file://" + new_file)
                await _background_work()

        assert script.steps("own") == [1, 2]
        assert self._passes_by_name(indexer) == [(named, 2)]
        ((_message, data),) = _records(caplog, "open_full")
        assert data["failed"] == "its includer pass by name is owed"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("started_by", ["save", "arrival", "retry"])
    async def test_an_open_does_not_overtake_a_running_pass_by_name(
        self, new_file, monkeypatch, caplog, started_by
    ):
        """It publishes while the pass runs, and the pass goes on to its end."""
        monkeypatch.setattr(pub_module, "_REINDEX_RETRY_DELAYS_S", (0.0,))
        named = ["/ws/includer.ivy"]
        indexer, script = self._just_appeared(named, new_file)
        lost = [TimeoutError("busy")] if started_by == "retry" else []
        script.effects("whole", *lost, None)
        for _ in lost:
            script.gate("whole")[1].set()
        entered, release = script.gate("whole")
        indexer.check_unchanged_open.return_value = OpenCheck(MagicMock(success=True))
        server, handlers = _server_with(indexer)
        if started_by == "arrival":
            indexer.resolver.folders_moved.side_effect = itertools.repeat(False)
            loop = asyncio.get_running_loop()
            server.reindex_after_disk_refresh([new_file], [], [], loop)
        else:
            await _save(handlers, "file://" + new_file)
        assert await asyncio.to_thread(entered.wait, 5)
        published = server.text_document_publish_diagnostics
        published.reset_mock()

        with caplog.at_level(logging.INFO):
            await asyncio.wait_for(_open(handlers, "file://" + new_file), 2)
            published.assert_called_once()
            release.set()
            await _background_work()

        assert script.steps("own") == [1]
        assert self._passes_by_name(indexer) == [(named, 1)] * (len(lost) + 1)
        assert _records(caplog, "superseded") == []

    @pytest.mark.asyncio
    async def test_an_open_does_not_overtake_a_pass_by_name_not_yet_begun(self):
        named = ["/ws/includer.ivy"]
        indexer, script = self._just_appeared(named)
        indexer.check_unchanged_open.return_value = OpenCheck(MagicMock(success=True))
        _server, handlers = _server_with(indexer)

        await _save(handlers)
        indexer.includers_by_name.assert_not_called()
        await _open(handlers)
        await _background_work()

        assert script.steps("own") == [1]
        assert self._passes_by_name(indexer) == [(named, 1)]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("step", ["own", "whole"])
    async def test_an_open_does_not_cancel_a_retry_that_waits(
        self, new_file, monkeypatch, caplog, step
    ):
        """The file's own re-index waits for its retry, or its pass by name does."""
        monkeypatch.setattr(pub_module, "_REINDEX_RETRY_DELAYS_S", (0.2,))
        named = ["/ws/includer.ivy"]
        indexer, script = self._just_appeared(named, new_file)
        script.effects(step, TimeoutError("busy"), None)
        indexer.check_unchanged_open.return_value = OpenCheck(MagicMock(success=True))
        server, handlers = _server_with(indexer)
        with caplog.at_level(logging.WARNING):
            await _save(handlers, "file://" + new_file)
            await _until(lambda: "retrying in the background" in caplog.text)
        published = server.text_document_publish_diagnostics
        published.reset_mock()

        await _open(handlers, "file://" + new_file)
        published.assert_called_once()
        await _background_work()

        assert script.steps("own") == [1]
        assert script.steps("whole") == [1, 1]
        assert self._passes_by_name(indexer)[-1] == (named, 1)

    @pytest.mark.asyncio
    async def test_a_pass_by_name_that_fails_after_an_open_is_left_to_the_next(self):
        """The open saw it run and started none; the pass stays owed."""
        named = ["/ws/includer.ivy"]
        indexer, script = self._just_appeared(named)
        script.effects("whole", RuntimeError("exploded"), None)
        entered, release = script.gate("whole")
        indexer.check_unchanged_open.return_value = OpenCheck(MagicMock(success=True))
        _server, handlers = _server_with(indexer)
        await _save(handlers)
        assert await asyncio.to_thread(entered.wait, 5)
        await asyncio.wait_for(_open(handlers), 2)
        release.set()
        await _background_work()
        assert self._passes_by_name(indexer) == [(named, 1)]

        await _open(handlers)
        await _background_work()

        assert self._passes_by_name(indexer) == [(named, 1), (named, 2)]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("begun", [False, True], ids=["queued", "running"])
    async def test_a_pass_by_name_that_was_cancelled_is_left_to_the_next_open(
        self, begun
    ):
        named = ["/ws/includer.ivy"]
        indexer, script = self._just_appeared(named)
        entered, release = script.gate("whole")
        indexer.check_unchanged_open.return_value = OpenCheck(MagicMock(success=True))
        _server, handlers = _server_with(indexer)
        await _save(handlers)
        if begun:
            assert await asyncio.to_thread(entered.wait, 5)
        for task in asyncio.all_tasks() - {asyncio.current_task()}:
            task.cancel()
        release.set()
        await _background_work()
        indexer.reindex_named.reset_mock()

        await _open(handlers)
        await _background_work()

        assert self._passes_by_name(indexer) == [(named, 2)]

    @pytest.mark.asyncio
    async def test_another_files_pass_by_name_does_not_stand_in_for_the_one_owed(
        self, new_file
    ):
        indexer, script = self._just_appeared(["/ws/includer.ivy"])
        script.effects("whole", RuntimeError("exploded"), None)
        indexer.check_unchanged_open.return_value = OpenCheck(MagicMock(success=True))
        server, handlers = _server_with(indexer)
        await _save(handlers)
        await _background_work()
        entered, release = script.gate("whole")
        loop = asyncio.get_running_loop()
        server.reindex_after_disk_refresh([new_file], [], [], loop)
        assert await asyncio.to_thread(entered.wait, 5)

        await _open(handlers)
        release.set()
        await _background_work()

        paths = [call.args[0] for call in indexer.reindex_named.call_args_list]
        assert sorted(paths) == sorted([PATH, PATH, new_file])

    @pytest.mark.asyncio
    async def test_another_files_waiting_retry_does_not_stand_in_either(
        self, new_file, monkeypatch
    ):
        monkeypatch.setattr(pub_module, "_REINDEX_RETRY_DELAYS_S", (30.0,))
        indexer, script = self._just_appeared(["/ws/includer.ivy"])
        script.effects("whole", RuntimeError("exploded"), TimeoutError("busy"), None)
        indexer.check_unchanged_open.return_value = OpenCheck(MagicMock(success=True))
        server, handlers = _server_with(indexer)
        await _save(handlers)
        await _background_work()
        loop = asyncio.get_running_loop()
        server.reindex_after_disk_refresh([new_file], [], [], loop)
        await _until(lambda: len(script.steps("whole")) == 2)

        await _open(handlers)
        await _until(lambda: len(script.steps("whole")) == 3)
        for task in asyncio.all_tasks() - {asyncio.current_task()}:
            task.cancel()

        paths = [call.args[0] for call in indexer.reindex_named.call_args_list]
        assert paths == [PATH, new_file, PATH]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("held", ["own", "diagnostics"])
    async def test_an_open_during_a_save_leaves_the_pass_owed_to_the_save(
        self, monkeypatch, held
    ):
        """The save goes on to its deep check and starts the pass itself."""
        named = ["/ws/includer.ivy"]
        indexer, script = self._just_appeared(named)
        script.effects("whole", RuntimeError("exploded"), None)
        indexer.check_unchanged_open.return_value = OpenCheck(MagicMock(success=True))
        server, handlers = _server_with(indexer)
        monkeypatch.setattr(
            "ivy_lsp.lsp.commands_helpers.resolve_check_target", lambda *_args: PATH
        )
        await _save(handlers)
        await _background_work()
        server.ivy.check.reset_mock()
        if held == "own":
            entered, release = script.gate("own")
        else:
            entered, release = threading.Event(), threading.Event()
            computed = pub_module.compute_diagnostics

            def _held(*args):
                if not entered.is_set():
                    entered.set()
                    assert release.wait(5), "the diagnostics were never released"
                return computed(*args)

            monkeypatch.setattr(pub_module, "compute_diagnostics", _held)

        save = asyncio.ensure_future(_save(handlers))
        assert await asyncio.to_thread(entered.wait, 5)
        await asyncio.wait_for(_open(handlers), 2)
        release.set()
        await save
        await _background_work()

        assert script.steps("own") == [1, 2]
        assert self._passes_by_name(indexer) == [(named, 1), (named, 2)]
        server.ivy.check.assert_called_once()

    @pytest.mark.asyncio
    async def test_two_new_files_are_followed_up_one_after_the_other(
        self, new_file, tmp_path
    ):
        second = tmp_path / "second.ivy"
        second.write_text("#lang ivy1.7\n")
        named = ["/ws/includer.ivy"]
        indexer, script = self._just_appeared(named)
        entered, release = script.gate("whole")
        server, _handlers = _server_with(indexer)
        loop = asyncio.get_running_loop()
        server.reindex_after_disk_refresh([new_file, str(second)], [], [], loop)
        assert await asyncio.to_thread(entered.wait, 5)
        assert len(script.steps("own")) == 1
        release.set()
        await _background_work()
        assert len(script.steps("own")) == len(script.steps("whole")) == 2

    @pytest.mark.asyncio
    async def test_an_arrival_ends_the_retry_of_an_older_pass_by_name(
        self, new_file, monkeypatch
    ):
        """The file is gone and back before the retry wakes; it stands for nothing."""
        monkeypatch.setattr(pub_module, "_REINDEX_RETRY_DELAYS_S", (30.0,))
        named = ["/ws/includer.ivy"]
        indexer, script = self._just_appeared(named, new_file)
        script.effects("whole", TimeoutError("busy"), RuntimeError("exploded"), None)
        indexer.check_unchanged_open.return_value = OpenCheck(MagicMock(success=True))
        server, handlers = _server_with(indexer)
        await _save(handlers, "file://" + new_file)
        await _until(lambda: len(script.steps("whole")) == 1)
        indexer.resolver.folders_moved.side_effect = itertools.repeat(False)
        loop = asyncio.get_running_loop()
        server.reindex_after_disk_refresh([new_file], [], [], loop)
        await _until(lambda: len(asyncio.all_tasks()) == 1)

        await _open(handlers, "file://" + new_file)
        await _background_work()

        assert self._passes_by_name(indexer) == [(named, n) for n in (1, 2, 3)]

    @pytest.mark.asyncio
    async def test_a_removals_pass_leaves_the_pass_by_name_owed(self):
        """It re-indexes the includers the gone file had, found without a search."""
        named, had = ["/ws/includer.ivy"], ["/ws/old_includer.ivy"]
        indexer, script = self._just_appeared(named)
        script.effects("own", RuntimeError("exploded"), None)
        server, handlers = _server_with(indexer)
        await _save(handlers)
        await _background_work()
        loop = asyncio.get_running_loop()
        server.reindex_after_disk_refresh([], [PATH], had, loop)
        await _background_work()
        assert self._passes_by_name(indexer) == [(had, 2)]
        script.unchanged = True

        await _save(handlers)
        await _background_work()

        assert self._passes_by_name(indexer) == [(had, 2), (named, 3)]

    @pytest.mark.asyncio
    async def test_a_search_that_ends_late_leaves_the_newer_saves_pass_owed(self):
        """The first save's search ends after the second save's search has failed."""
        entered, release = threading.Event(), threading.Event()
        failed = threading.Event()
        named = ["/ws/includer.ivy"]
        searches = itertools.count(1)

        def search(_path: str) -> list[str]:
            nth = next(searches)
            if nth == 1:
                entered.set()
                assert release.wait(5), "the search was never released"
                return []
            if nth == 2:
                failed.set()
                raise RuntimeError("exploded")
            return named

        indexer, script = self._just_appeared(named)
        indexer.includers_by_name.side_effect = search
        _server, handlers = _server_with(indexer)
        await _save(handlers)
        assert await asyncio.to_thread(entered.wait, 5)
        await _save(handlers)
        assert await asyncio.to_thread(failed.wait, 5), "the pass was not by name"
        release.set()
        await _background_work()
        assert self._passes_by_name(indexer) == []
        script.unchanged = True

        await _save(handlers)
        await _background_work()

        assert self._passes_by_name(indexer) == [(named, 3)]


# ===========================================================================
# 10. A document published while set-up ran is published again when it ends
# ===========================================================================


def _server_in_set_up(indexer: MagicMock | None = None):
    """Return a server mock still setting up, its handlers, and the replay entry.

    The document at ``URI`` is open. The entry is what ``register`` returns:
    the server calls it from its set-up thread once set-up has ended.
    """
    server = diagnostics_server()
    server.indexer = indexer
    server.initializing = True
    handlers: dict = {}

    def fake_feature(method, options=None):
        def decorator(fn):
            handlers[method] = fn
            return fn

        return decorator

    server.feature = fake_feature
    replay = pub_module.register(server)
    doc = server.workspace.get_text_document.return_value
    server.workspace.text_documents = _open_as(doc, URI)
    return server, handlers, replay


def _end_set_up(server, indexer: MagicMock, pipeline: MagicMock | None) -> None:
    """Give *server* what set-up builds, and mark set-up as ended."""
    server.indexer = indexer
    server.analysis_pipeline = pipeline
    server.initializing = False


async def _replay_from_set_up_thread(replay) -> None:
    """Call the replay entry from another thread, as set-up does, and await its work."""
    future = await asyncio.to_thread(replay)
    if future is not None:
        await asyncio.wrap_future(future)


class TestOpensFromSetUpArePublishedAgain:
    """A document diagnosed while set-up ran gets the open's full path."""

    @staticmethod
    def _pipeline(result: object) -> MagicMock:
        pipeline = MagicMock()
        pipeline.analyze.return_value = result
        return pipeline

    @staticmethod
    def _computed_from(monkeypatch) -> list:
        """Record the analysis result each diagnostics computation was handed."""
        handed: list = []

        def compute(_parser, _source, _filepath, _indexer, _model, parse_result=None):
            handed.append(parse_result)
            return []

        monkeypatch.setattr(pub_module, "compute_diagnostics", compute)
        return handed

    @pytest.mark.asyncio
    async def test_an_open_before_the_indexer_existed_takes_the_full_path_again(
        self, monkeypatch, caplog
    ):
        handed = self._computed_from(monkeypatch)
        server, handlers, replay = _server_in_set_up(indexer=None)
        await _open(handlers)
        assert server.text_document_publish_diagnostics.call_count == 1

        analysed = object()
        indexer, script = _make_indexer()
        pipeline = self._pipeline(analysed)
        _end_set_up(server, indexer, pipeline)
        with caplog.at_level(logging.INFO):
            await _replay_from_set_up_thread(replay)

        assert script.steps("own") == [1]
        assert pipeline.analyze.call_args.args[2] == "change"
        assert handed == [None, analysed]
        assert server.text_document_publish_diagnostics.call_count == 2
        [(message, data)] = _records(caplog, "setup_replay")
        assert message == "Open published again after set-up"
        assert data["filepath"] == PATH

    @pytest.mark.asyncio
    async def test_an_open_before_the_pipeline_existed_skips_the_unchanged_shortcut(
        self, monkeypatch
    ):
        handed = self._computed_from(monkeypatch)
        indexer, script = _make_indexer()
        server, handlers, replay = _server_in_set_up(indexer=indexer)
        await _open(handlers)
        # The index now recognises the open as unchanged: an open through the
        # handler would publish from the cached parse with no analysis.
        indexer.check_unchanged_open.return_value = OpenCheck(MagicMock())

        analysed = object()
        pipeline = self._pipeline(analysed)
        _end_set_up(server, indexer, pipeline)
        await _replay_from_set_up_thread(replay)

        assert script.steps("own")[:2] == [1, 2]
        pipeline.analyze.assert_called_once()
        assert handed[-1] is analysed

    @pytest.mark.asyncio
    async def test_an_open_after_set_up_is_not_replayed(self):
        indexer, script = _make_indexer()
        server, handlers, replay = _server_in_set_up(indexer=indexer)
        _end_set_up(server, indexer, self._pipeline(None))

        await _open(handlers)
        assert replay() is None

        assert script.steps("own") == [1]
        assert server.text_document_publish_diagnostics.call_count == 1

    @pytest.mark.asyncio
    async def test_a_document_saved_after_set_up_is_not_replayed(self, caplog):
        indexer, script = _make_indexer()
        server, handlers, replay = _server_in_set_up(indexer=indexer)
        await _open(handlers)
        _end_set_up(server, indexer, self._pipeline(None))

        await _save(handlers)
        with caplog.at_level(logging.INFO):
            await _replay_from_set_up_thread(replay)

        assert script.steps("own") == [1, 2]
        assert _records(caplog, "setup_replay") == []

    @pytest.mark.asyncio
    async def test_a_document_closed_during_set_up_is_not_replayed(self):
        indexer, script = _make_indexer()
        server, handlers, replay = _server_in_set_up(indexer=indexer)
        await _open(handlers)
        params = MagicMock()
        params.text_document.uri = URI
        handlers[lsp.TEXT_DOCUMENT_DID_CLOSE](params)
        _end_set_up(server, indexer, self._pipeline(None))

        await _replay_from_set_up_thread(replay)

        assert script.steps("own") == [1]

    @pytest.mark.asyncio
    async def test_a_change_during_set_up_marks_the_document_too(self):
        indexer, script = _make_indexer()
        server, handlers, replay = _server_in_set_up(indexer=indexer)
        await _event(handlers, lsp.TEXT_DOCUMENT_DID_CHANGE)
        _end_set_up(server, indexer, self._pipeline(None))

        await _replay_from_set_up_thread(replay)

        assert script.steps("own") == [1]

    @pytest.mark.asyncio
    async def test_a_newer_save_overtakes_a_replay(self, caplog):
        indexer, script = _make_indexer()
        server, handlers, replay = _server_in_set_up(indexer=indexer)
        await _open(handlers)
        _end_set_up(server, indexer, self._pipeline(None))
        entered, release = script.gate("own")

        with caplog.at_level(logging.INFO):
            future = await asyncio.to_thread(replay)
            await _until(entered.is_set)
            save = asyncio.ensure_future(_save(handlers))
            await _until(lambda: indexer.next_reindex_generation.call_count == 3)
            release.set()
            await asyncio.wrap_future(future)
            await save

        assert script.steps("own") == [1, 2, 3]
        # The open's own includer pass may have been stopped by the replay too.
        replay_stops = [
            data["step"]
            for _m, data in _records(caplog, "superseded")
            if data["generation"] == 2
        ]
        assert replay_stops == ["re-index"]
        assert server.text_document_publish_diagnostics.call_count == 2

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("unchanged", "expected"),
        [(True, "Includer pass skipped"), (False, "Includer pass started")],
        ids=["content-the-index-last-read", "no-record"],
    )
    async def test_the_replays_includer_pass_follows_the_disk(
        self, unchanged, expected, caplog
    ):
        indexer, script = _make_indexer(includers=("/ws/includer.ivy",))
        server, handlers, replay = _server_in_set_up(indexer=indexer)
        await _open(handlers)
        # A replay that overtakes the open's own includer pass runs it again.
        await _background_work()
        _end_set_up(server, indexer, self._pipeline(None))
        script.unchanged = unchanged

        def replayed() -> list[str]:
            records = _records(caplog, "includers")
            return [m for m, data in records if data["generation"] == 2]

        with caplog.at_level(logging.INFO):
            await _replay_from_set_up_thread(replay)
            await _until(replayed)

        assert replayed()[0] == expected

    @pytest.mark.asyncio
    async def test_no_replay_when_set_up_ended_without_the_pipeline(self, caplog):
        indexer, script = _make_indexer()
        server, handlers, replay = _server_in_set_up(indexer=indexer)
        await _open(handlers)
        _end_set_up(server, indexer, None)

        with caplog.at_level(logging.INFO):
            await _replay_from_set_up_thread(replay)

        assert script.steps("own") == [1]
        assert server.text_document_publish_diagnostics.call_count == 1
        [(message, data)] = _records(caplog, "setup_replay")
        assert message == "No replay: set-up ended without the analysis pipeline"
        assert data["marked"] == 1

    @pytest.mark.asyncio
    async def test_the_documents_are_replayed_once(self):
        indexer, script = _make_indexer()
        server, handlers, replay = _server_in_set_up(indexer=indexer)
        await _open(handlers)
        _end_set_up(server, indexer, self._pipeline(None))

        await _replay_from_set_up_thread(replay)
        await _replay_from_set_up_thread(replay)

        assert script.steps("own") == [1, 2]

    @pytest.mark.asyncio
    async def test_a_document_that_fails_does_not_stop_the_others(
        self, monkeypatch, caplog
    ):
        other_uri = "file:///ws/other.ivy"

        def compute(_parser, _source, filepath, *_args, **_kwargs):
            if filepath == PATH:
                raise RuntimeError("diagnostics exploded")
            return []

        indexer, _script = _make_indexer()
        server, handlers, replay = _server_in_set_up(indexer=indexer)
        doc = server.workspace.get_text_document.return_value
        server.workspace.text_documents = _open_as(doc, URI, other_uri)
        await _open(handlers)
        await _open(handlers, other_uri)
        monkeypatch.setattr(pub_module, "compute_diagnostics", compute)
        published_before = server.text_document_publish_diagnostics.call_count
        _end_set_up(server, indexer, self._pipeline(None))

        with caplog.at_level(logging.WARNING):
            await _replay_from_set_up_thread(replay)

        calls = server.text_document_publish_diagnostics.call_args_list
        assert [c.args[0].uri for c in calls[published_before:]] == [other_uri]
        assert any(
            r.getMessage() == f"Publishing {URI} again after set-up failed"
            for r in caplog.records
        )

    @pytest.mark.asyncio
    async def test_a_document_closed_while_another_is_replayed_stays_closed(
        self, monkeypatch
    ):
        """Its close cleared it, and nothing would clear it again."""
        other_uri = "file:///ws/other.ivy"
        indexer, _script = _make_indexer()
        server, handlers, replay = _server_in_set_up(indexer=indexer)
        doc = server.workspace.get_text_document.return_value
        server.workspace.text_documents = _open_as(doc, URI, other_uri)
        await _open(handlers)
        await _open(handlers, other_uri)
        loop = asyncio.get_running_loop()

        async def close():
            if server.workspace.text_documents.pop(other_uri, None):
                _event(handlers, lsp.TEXT_DOCUMENT_DID_CLOSE, other_uri)

        def compute(*_args, **_kwargs):
            asyncio.run_coroutine_threadsafe(close(), loop).result()
            return [make_diagnostic("late")]

        monkeypatch.setattr(pub_module, "compute_diagnostics", compute)
        _end_set_up(server, indexer, self._pipeline(None))
        await _replay_from_set_up_thread(replay)

        calls = server.text_document_publish_diagnostics.call_args_list
        last = {call.args[0].uri: call.args[0].diagnostics for call in calls}
        assert last[other_uri] == []
        assert [d.message for d in last[URI]] == ["late"]

    @pytest.mark.asyncio
    async def test_a_replay_that_fails_as_a_whole_is_logged(self, caplog):
        indexer, _script = _make_indexer()
        server, handlers, replay = _server_in_set_up(indexer=indexer)
        await _open(handlers)

        def lookup_fails(_server):
            raise RuntimeError("the pipeline lookup failed")

        # Each MagicMock has a class of its own, so this reaches this server only.
        type(server).analysis_pipeline = property(lookup_fails)
        server.initializing = False

        with caplog.at_level(logging.WARNING):
            future = await asyncio.to_thread(replay)
            with pytest.raises(RuntimeError):
                await asyncio.wrap_future(future)
            await asyncio.sleep(0.05)

        assert any(
            r.getMessage() == "The replay of the documents opened during set-up failed"
            for r in caplog.records
        )


# ===========================================================================
# 11. A close of a document that held unsaved text re-reads the disk
# ===========================================================================

#: A file's text on disk, the unsaved text typed over it, and the text typed
#: over that. Each tags its one line, so the semantic model's rows show which
#: text they were made from.
ON_DISK = "#lang ivy1.7\n\ntype pkt # [rfc9000:17.2]\n"
TYPED = "#lang ivy1.7\n\ntype pkt # [rfc9000:12.4]\n"
RETYPED = "#lang ivy1.7\n\ntype pkt # [rfc9000:19.1]\n"


class TestACloseOfUnsavedTextReReadsTheDisk:
    """A document closed with unsaved text gives the semantic model its disk text back.

    A change's analysis writes the unsaved text's rows into the model. The
    close analyses the file's disk text again, after any change analysis still
    running, and puts that analysis on record for the next open.
    """

    @pytest.fixture
    def closing(self, tmp_path):
        """A server over one file on disk, with a real overlay, pipeline and model."""
        path = os.path.join(os.path.realpath(tmp_path), "doc.ivy")
        with open(path, "w") as f:
            f.write(ON_DISK)
        indexer, _script = _make_indexer()
        server, handlers = _server_with(indexer)
        server.workspace_context = SimpleNamespace(unsaved_overlay=UnsavedOverlay())
        model = SemanticModel()
        parser = MagicMock()
        parser.parse.return_value = parser_session.ParseResult()
        server.semantic_model = model
        server.analysis_pipeline = AnalysisPipeline(
            model=model,
            parser_adapter=parser,
            enrichment_adapter=NullAstEnrichmentAdapter(),
            compiler_adapter=NullCompilerAdapter(),
        )
        document = server.workspace.get_text_document.return_value
        document.source = ON_DISK
        return SimpleNamespace(
            server=server,
            handlers=handlers,
            indexer=indexer,
            model=model,
            document=document,
            path=path,
            uri="file://" + path,
        )

    @staticmethod
    def _buffer(closing, text: str) -> None:
        """Make *text* the client's buffer, at a newer version."""
        closing.document.source = text
        closing.document.version += 1

    @classmethod
    async def _type(cls, closing) -> None:
        """Type over the buffer and wait until its analysis is in the model."""
        cls._buffer(closing, TYPED)
        await _event(closing.handlers, lsp.TEXT_DOCUMENT_DID_CHANGE, closing.uri)
        await _until(lambda: _tags(closing.model, closing.path) == ["rfc9000:12.4"])

    @staticmethod
    async def _close(closing) -> None:
        """Close the document and wait for the work the close started."""
        _event(closing.handlers, lsp.TEXT_DOCUMENT_DID_CLOSE, closing.uri)
        await _background_work()

    @classmethod
    async def _reopen(cls, closing) -> None:
        """Open the document again with the disk text as its buffer."""
        cls._buffer(closing, ON_DISK)
        await _open(closing.handlers, closing.uri)

    @pytest.mark.asyncio
    async def test_the_models_rows_are_the_disk_texts_again(self, closing):
        await self._type(closing)

        await self._close(closing)

        assert _tags(closing.model, closing.path) == ["rfc9000:17.2"]

    @pytest.mark.asyncio
    async def test_a_close_with_no_unsaved_text_analyses_nothing(
        self, closing, monkeypatch
    ):
        pipeline = closing.server.analysis_pipeline
        analyze = MagicMock(wraps=pipeline.analyze)
        monkeypatch.setattr(pipeline, "analyze", analyze)
        await _open(closing.handlers, closing.uri)
        assert analyze.call_count == 1

        await self._close(closing)

        assert analyze.call_count == 1

    @staticmethod
    def _hold(closing, monkeypatch, text: str) -> SimpleNamespace:
        """Hold the analysis of *text* in its worker until it is released.

        Returns:
            The hold's events: ``entered`` once the analysis waits, ``release``
            to let it go on, and ``done`` once it has written its rows.
        """
        pipeline = closing.server.analysis_pipeline
        real_analyze = pipeline.analyze
        held = SimpleNamespace(
            entered=threading.Event(), release=threading.Event(), done=threading.Event()
        )

        def held_analyze(source, filepath, trigger="change", **kwargs):
            if source != text:
                return real_analyze(source, filepath, trigger, **kwargs)
            held.entered.set()
            assert held.release.wait(5), "the held analysis was never released"
            try:
                return real_analyze(source, filepath, trigger, **kwargs)
            finally:
                held.done.set()

        monkeypatch.setattr(pipeline, "analyze", held_analyze)
        return held

    @staticmethod
    async def _close_while_held(closing, held: SimpleNamespace) -> None:
        """Close while *held* waits, release it, and wait for all that follows."""
        _event(closing.handlers, lsp.TEXT_DOCUMENT_DID_CLOSE, closing.uri)
        # A re-read that did not wait for the held analysis lands in here.
        await asyncio.sleep(0.2)
        held.release.set()
        await _until(held.done.is_set)
        await _background_work()

    @pytest.mark.asyncio
    async def test_a_change_analysis_still_running_cannot_land_last(
        self, closing, monkeypatch
    ):
        held = self._hold(closing, monkeypatch, TYPED)
        self._buffer(closing, TYPED)
        await _event(closing.handlers, lsp.TEXT_DOCUMENT_DID_CHANGE, closing.uri)
        await _until(held.entered.is_set)

        await self._close_while_held(closing, held)

        assert _tags(closing.model, closing.path) == ["rfc9000:17.2"]

    @pytest.mark.asyncio
    async def test_an_older_change_analysis_still_running_cannot_land_last(
        self, closing, monkeypatch
    ):
        held = self._hold(closing, monkeypatch, TYPED)
        self._buffer(closing, TYPED)
        await _event(closing.handlers, lsp.TEXT_DOCUMENT_DID_CHANGE, closing.uri)
        await _until(held.entered.is_set)
        self._buffer(closing, RETYPED)
        await _event(closing.handlers, lsp.TEXT_DOCUMENT_DID_CHANGE, closing.uri)
        await _until(lambda: _tags(closing.model, closing.path) == ["rfc9000:19.1"])

        await self._close_while_held(closing, held)

        assert _tags(closing.model, closing.path) == ["rfc9000:17.2"]

    @pytest.mark.asyncio
    @EACH_WAY_TO_SPOIL_A_FILE
    async def test_a_file_that_cannot_be_read_leaves_no_rows(self, spoil, closing):
        await self._type(closing)
        spoil(closing.path)

        await self._close(closing)

        assert closing.model.get_nodes_in_file(closing.path) == []
        assert not closing.server.analysis_pipeline.is_file_analyzed(closing.path)

    @pytest.mark.asyncio
    async def test_a_failed_re_read_leaves_the_next_open_to_analyse(
        self, closing, monkeypatch
    ):
        closing.indexer.matches_indexed_content.return_value = True
        closing.indexer.reindex_clock.return_value = 7
        await _open(closing.handlers, closing.uri)
        pipeline = closing.server.analysis_pipeline
        real_analyze = pipeline.analyze

        def disk_analysis_fails(source, filepath, trigger="change", **kwargs):
            if source == ON_DISK:
                raise RuntimeError("the analysis of the disk text failed")
            return real_analyze(source, filepath, trigger, **kwargs)

        monkeypatch.setattr(pipeline, "analyze", disk_analysis_fails)
        await self._type(closing)
        await self._close(closing)

        await self._reopen(closing)

        assert closing.indexer.check_unchanged_open.call_args.args[2] is None

    @pytest.mark.asyncio
    async def test_the_re_read_is_on_record_from_its_own_reading(self, closing):
        closing.indexer.matches_indexed_content.return_value = True
        closing.indexer.reindex_clock.side_effect = itertools.count(1).__next__
        await _open(closing.handlers, closing.uri)
        await self._type(closing)
        await self._close(closing)

        await self._reopen(closing)

        # The open read the clock at 1, the close's analysis at 2.
        assert closing.indexer.check_unchanged_open.call_args.args[2] == 2

    @pytest.mark.asyncio
    async def test_an_on_save_compile_running_at_the_close_keeps_its_result(
        self, closing
    ):
        callbacks = []
        compiler = MagicMock()
        compiler.compile_background.side_effect = (
            lambda source, filepath, callback: callbacks.append(callback)
        )
        parser = MagicMock()
        parser.parse.return_value = parser_session.ParseResult()
        pipeline = AnalysisPipeline(
            model=closing.model,
            parser_adapter=parser,
            enrichment_adapter=NullAstEnrichmentAdapter(),
            compiler_adapter=compiler,
        )
        closing.server.analysis_pipeline = pipeline
        await self._type(closing)
        # A compile of the disk text is still running when the document closes.
        pipeline.run_tier3_background(ON_DISK, closing.path)

        await self._close(closing)
        assert _tags(closing.model, closing.path) == ["rfc9000:17.2"]
        (deliver,) = callbacks
        deliver(CompileResult(success=True))

        (row,) = pipeline.get_tier3_file_results()
        assert (row["file"], row["success"], row["marker"]) == (
            closing.path,
            True,
            None,
        )


# ===========================================================================
# 12. A save's deep check: the including test, the document's own diagnostics
# ===========================================================================


class TestASavesDeepCheck:
    """A save checks the test that includes the document, through the Ivy runner.

    A run of a test reports on every file it includes; the document shows the
    diagnostics whose file is its own, and those that name no file. A check
    that cannot run or times out leaves the document no deep diagnostics.
    """

    TEST = "/ws/test.ivy"

    def _saved_module(self, monkeypatch, interpreter: ScriptedInterpreter):
        """Return a server whose saved document is a module the test includes."""
        monkeypatch.setattr(
            commands_helpers, "resolve_check_target", lambda *a: self.TEST
        )
        monkeypatch.setattr(
            pub_module, "compute_diagnostics", lambda *a: [make_diagnostic("fast")]
        )
        indexer, _script = _make_indexer()
        server, handlers = _server_with(indexer)
        _give_runner(server, interpreter)
        return server, handlers

    @staticmethod
    def _published(server) -> list[list[str]]:
        calls = server.text_document_publish_diagnostics.call_args_list
        return [[d.message for d in call.args[0].diagnostics] for call in calls]

    async def _save_and_check(self, server, handlers) -> None:
        """Save, then wait for the fast publish and the deep check's."""
        published = len(self._published(server))
        await _save(handlers)
        await _until(lambda: len(self._published(server)) == published + 2)

    @pytest.mark.asyncio
    async def test_the_module_shows_its_own_and_the_fileless_diagnostics(
        self, monkeypatch
    ):
        server, handlers = self._saved_module(
            monkeypatch,
            ScriptedInterpreter(
                "test.ivy:3: error: elsewhere",
                "saved.ivy:5: error: here",
                "ValueError: no file named",
                ok=False,
            ),
        )

        await self._save_and_check(server, handlers)

        last = server.text_document_publish_diagnostics.call_args.args[0]
        assert [d.message for d in last.diagnostics] == [
            "fast",
            "here",
            "ValueError: no file named",
        ]
        assert [d.range.start.line for d in last.diagnostics[1:]] == [4, 0]

    @pytest.mark.asyncio
    async def test_the_check_runs_on_the_including_test_for_30_s(self, monkeypatch):
        interpreter = ScriptedInterpreter()
        server, handlers = self._saved_module(monkeypatch, interpreter)

        await self._save_and_check(server, handlers)

        [call] = interpreter.calls
        assert call.argv[-1] == "test.ivy"
        assert call.timeout == 30.0

    @pytest.mark.asyncio
    async def test_ivy_that_cannot_run_starts_nothing_and_leaves_no_deep_diagnostics(
        self, monkeypatch
    ):
        interpreter = ScriptedInterpreter(missing={"ivy_check"})
        server, handlers = self._saved_module(monkeypatch, interpreter)

        await self._save_and_check(server, handlers)

        assert interpreter.calls == []
        assert self._published(server) == [["fast"], ["fast"]]
        assert server.diagnostic_cache.get(URI).deep_diagnostics == []
        # The save's store, the deep store (an empty list over none), and the
        # ask that follows every deep check.
        assert server.ask_for_new_pull.call_count == 3

    @pytest.mark.asyncio
    async def test_a_timed_out_check_clears_the_last_saves_deep_diagnostics(
        self, monkeypatch, caplog
    ):
        interpreter = ScriptedInterpreter("saved.ivy:5: error: here", ok=False)
        server, handlers = self._saved_module(monkeypatch, interpreter)
        await self._save_and_check(server, handlers)
        assert self._published(server)[-1] == ["fast", "here"]
        interpreter.reply = ProcessRun(
            ok=False,
            output_lines=["saved.ivy:7: error: partial"],
            message="Timed out after 30.0s",
            duration=30.0,
            timed_out=True,
        )
        server.ask_for_new_pull.reset_mock()

        with caplog.at_level(logging.WARNING, logger="ivy_lsp.lsp.diagnostics"):
            await self._save_and_check(server, handlers)

        # The same text again: the cache held the first save's deep list.
        assert self._published(server)[-1] == ["fast"]
        assert server.diagnostic_cache.get(URI).deep_diagnostics == []
        # The save's store kept the entry and asked none; the cleared deep
        # list asks, and so does the ask that follows every deep check.
        assert server.ask_for_new_pull.call_count == 2
        assert [
            r.levelno
            for r in caplog.records
            if f"Deep diagnostics timed out for {self.TEST}" in r.getMessage()
        ] == [logging.WARNING]


class TestTheDeepCheckRunsOnTheCheckTarget:
    """A save's deep check runs on the check target, or refreshes when it has none.

    The indexer answers from one layout: an entry point and a harness, each with
    a module, and files the index holds no row for yet.
    """

    @staticmethod
    def _saved(monkeypatch, case, interpreter):
        monkeypatch.setattr(
            pub_module, "compute_diagnostics", lambda *a: [make_diagnostic("fast")]
        )
        index = save_targets.save_index()
        indexer, _script = _make_indexer()
        indexer.requirement_graph = index.requirement_graph
        indexer.holds_export_row.side_effect = index.holds_export_row
        indexer.is_file_placed_as_test.side_effect = index.is_file_placed_as_test
        server, handlers = _server_with(indexer)
        _give_runner(server, interpreter)
        server.workspace.get_text_document.return_value.source = case.text
        return server, handlers

    @pytest.mark.asyncio
    @pytest.mark.parametrize("case", save_targets.CASES, ids=save_targets.CASE_IDS)
    async def test_deep_check(self, monkeypatch, case):
        interpreter = ScriptedInterpreter()
        server, handlers = self._saved(monkeypatch, case, interpreter)

        await _save(handlers, uri=f"file://{case.filepath}")
        # The save's store asks, then the deep task: its store, when there is a
        # check target, and the ask that ends it either way.
        asks = 2 if case.check is None else 3
        await _until(lambda: server.ask_for_new_pull.call_count == asks)

        if case.check is None:
            assert interpreter.calls == []
            assert server.text_document_publish_diagnostics.call_count == 1
        else:
            [call] = interpreter.calls
            assert call.argv[-1] == os.path.basename(case.check)


class TestEveryEventStoreAsksForANewPull:
    """Each store an event makes asks a pull client to pull again when it changed.

    A journal records, in order, each ask (``"ask"``) and each publish (its
    messages): every event stores right before it publishes, so the entry just
    before a publish tells whether that store asked.
    """

    @staticmethod
    def _journal(server) -> list:
        journal: list = []
        server.ask_for_new_pull.side_effect = lambda: journal.append("ask")
        server.text_document_publish_diagnostics.side_effect = lambda p: (
            journal.append([d.message for d in p.diagnostics])
        )
        return journal

    @pytest.mark.asyncio
    async def test_an_unchanged_open_asks_when_it_stores_a_new_entry(self, monkeypatch):
        monkeypatch.setattr(
            pub_module, "compute_diagnostics", lambda *a: [make_diagnostic("cached")]
        )
        indexer, _script = _make_indexer()
        indexer.check_unchanged_open.return_value = OpenCheck(MagicMock(success=True))
        server, handlers = _server_with(indexer)
        journal = self._journal(server)

        await _open(handlers)

        assert journal == ["ask", ["cached"]]

    @staticmethod
    def _opened_with_an_includer(monkeypatch, *lists: str):
        """Open a document whose includer pass republishes it and its includer.

        The diagnostics computed read each of *lists* in turn, then the last.
        """
        left = list(lists)

        def compute(*_args):
            return [make_diagnostic(left.pop(0) if len(left) > 1 else left[0])]

        monkeypatch.setattr(pub_module, "compute_diagnostics", compute)
        indexer, _script = _make_indexer(includers=("/ws/includer.ivy",))
        indexer.indexed_parse.return_value = MagicMock(success=True)
        server, handlers = _server_with(indexer)
        doc = server.workspace.get_text_document.return_value
        server.workspace.text_documents = _open_as(doc, URI, "file:///ws/includer.ivy")
        return server, handlers

    @pytest.mark.asyncio
    async def test_a_republish_that_changes_the_entry_asks(self, monkeypatch):
        server, handlers = self._opened_with_an_includer(monkeypatch, "first", "fresh")
        journal = self._journal(server)

        await _open(handlers)
        await _until(lambda: len(journal) == 6)

        # The open, the document's republish, then its includer's first store.
        assert journal == ["ask", ["first"], "ask", ["fresh"], "ask", ["fresh"]]

    @pytest.mark.asyncio
    async def test_a_republish_that_keeps_the_entry_asks_none(self, monkeypatch):
        server, handlers = self._opened_with_an_includer(monkeypatch, "same")
        journal = self._journal(server)

        await _open(handlers)
        await _until(lambda: len(journal) == 5)

        assert journal == ["ask", ["same"], ["same"], "ask", ["same"]]

    @staticmethod
    def _saved(monkeypatch, check_target, interpreter):
        monkeypatch.setattr(
            commands_helpers, "resolve_check_target", lambda *a: check_target
        )
        monkeypatch.setattr(
            pub_module, "compute_diagnostics", lambda *a: [make_diagnostic("fast")]
        )
        indexer, _script = _make_indexer()
        server, handlers = _server_with(indexer)
        _give_runner(server, interpreter)
        return server, handlers

    @pytest.mark.asyncio
    async def test_the_deep_store_asks_and_the_deep_task_asks_again(self, monkeypatch):
        server, handlers = self._saved(
            monkeypatch,
            "/ws/test.ivy",
            ScriptedInterpreter("saved.ivy:5: error: here", ok=False),
        )
        journal = self._journal(server)

        await _save(handlers)
        await _until(lambda: len(journal) == 5)

        assert journal == ["ask", ["fast"], "ask", ["fast", "here"], "ask"]

    @pytest.mark.asyncio
    async def test_a_deep_store_that_keeps_the_entry_still_ends_with_an_ask(
        self, monkeypatch
    ):
        server, handlers = self._saved(
            monkeypatch,
            "/ws/test.ivy",
            ScriptedInterpreter("saved.ivy:5: error: here", ok=False),
        )
        journal = self._journal(server)
        await _save(handlers)
        await _until(lambda: len(journal) == 5)

        await _save(handlers)
        await _until(lambda: len(journal) == 8)

        # The save's own publish keeps what Ivy said of the same text.
        assert journal[5:] == [["fast", "here"], ["fast", "here"], "ask"]

    @pytest.mark.asyncio
    async def test_a_save_with_no_check_target_ends_with_an_ask(self, monkeypatch):
        interpreter = ScriptedInterpreter()
        server, handlers = self._saved(monkeypatch, None, interpreter)
        journal = self._journal(server)

        await _save(handlers)
        await _until(lambda: len(journal) == 3)

        assert interpreter.calls == []
        assert journal == ["ask", ["fast"], "ask"]


# ===========================================================================
# 13. What this server counts that the disk does not hold
# ===========================================================================

#: A manifest holding the requirement each of ON_DISK and TYPED tags.
COUNTED_MANIFEST = (
    "rfc: RFC9000\n"
    "requirements:\n"
    "  rfc9000:17.2:\n"
    "    text: The disk text MUST be counted.\n"
    "    section: '17.2'\n"
    "    level: MUST\n"
    "    layer: transport\n"
    "    testable: true\n"
    "  rfc9000:12.4:\n"
    "    text: Unsaved text MUST be named.\n"
    "    section: '12.4'\n"
    "    level: MUST\n"
    "    layer: transport\n"
    "    testable: true\n"
)


class TestTheCountedTextIsComparedWithTheDisk:
    """The server names each file whose rows come from text the disk no longer holds.

    A differing file that is open is an unsaved document, with the client's
    version; any other changed on disk after the server read it. A file whose
    rows match the disk is not named, and nothing is removed from the counts.
    """

    @pytest.fixture
    def counting(self, tmp_path):
        """A server over one file on disk, with a real overlay, pipeline and model."""
        # pygls keeps a document under its URI unquoted, which is no URI here.
        root = os.path.join(os.path.realpath(tmp_path), "a #1 100%25")
        os.mkdir(root)
        path = os.path.join(root, "doc.ivy")
        with open(path, "w") as f:
            f.write(ON_DISK)
        indexer, _script = _make_indexer()
        indexer.workspace_root = root
        indexer.requirement_graph = None
        # The one workspace file: a coverage reading credits only the files it counts.
        indexer.resolver.find_all_ivy_files.return_value = [path]
        server, handlers = _server_with(indexer)
        server.workspace_context = SimpleNamespace(unsaved_overlay=UnsavedOverlay())
        model = SemanticModel()
        parser = MagicMock()
        parser.parse.return_value = parser_session.ParseResult()
        server.semantic_model = model
        server.analysis_pipeline = AnalysisPipeline(
            model=model,
            parser_adapter=parser,
            enrichment_adapter=NullAstEnrichmentAdapter(),
            compiler_adapter=NullCompilerAdapter(),
        )
        document = server.workspace.get_text_document.return_value
        document.source = ON_DISK
        return SimpleNamespace(
            server=server,
            handlers=handlers,
            model=model,
            document=document,
            root=root,
            path=path,
            uri=Path(path).as_uri(),
        )

    @staticmethod
    def _report(counting) -> dict:
        """Return the report the server's sidecar tools read."""
        return ToolContext.from_lsp_server(counting.server).counted_text_report()

    @staticmethod
    async def _open_with(counting, text: str, version: int) -> None:
        """Open the document with *text* as the client's text, at *version*."""
        counting.document.source = text
        counting.document.version = version
        counting.document.uri = counting.uri
        documents = {unquote(counting.uri): counting.document}
        counting.server.workspace.text_documents = documents
        await _open(counting.handlers, counting.uri)
        await _background_work()

    @staticmethod
    def _read_from_disk(counting) -> None:
        """Analyse the file from disk, as the start-up bulk pass does."""
        counting.server.analysis_pipeline.run_bulk_t1_t2(
            [counting.path], include_t2=False
        )

    @staticmethod
    def _rewrite(counting, text: str) -> None:
        """Change the file on disk with no event, as another session would."""
        with open(counting.path, "w") as f:
            f.write(text)

    @pytest.mark.asyncio
    async def test_an_open_whose_text_the_disk_lacks_is_counted_and_named(
        self, counting
    ):
        await self._open_with(counting, TYPED, version=3)

        assert _tags(counting.model, counting.path) == ["rfc9000:12.4"]
        assert self._report(counting) == {
            "unsaved_documents": [{"path": "doc.ivy", "version": 3}]
        }

    @pytest.mark.asyncio
    async def test_an_open_whose_text_is_the_disks_is_not_named(self, counting):
        await self._open_with(counting, ON_DISK, version=1)

        assert _tags(counting.model, counting.path) == ["rfc9000:17.2"]
        assert self._report(counting) == {}

    def test_a_file_changed_on_disk_after_it_was_read_is_named(self, counting):
        self._read_from_disk(counting)
        self._rewrite(counting, TYPED)

        assert _tags(counting.model, counting.path) == ["rfc9000:17.2"]
        assert self._report(counting) == {"changed_on_disk": [{"path": "doc.ivy"}]}

    def test_a_file_unchanged_since_it_was_read_is_not_named(self, counting):
        self._read_from_disk(counting)

        assert self._report(counting) == {}

    @EACH_WAY_TO_SPOIL_A_FILE
    def test_a_file_that_cannot_be_read_any_more_is_named(self, spoil, counting):
        self._read_from_disk(counting)
        spoil(counting.path)

        assert self._report(counting) == {"changed_on_disk": [{"path": "doc.ivy"}]}

    @pytest.mark.asyncio
    async def test_a_close_that_re_reads_the_disk_leaves_nothing_named(self, counting):
        await self._open_with(counting, ON_DISK, version=1)
        counting.document.source = TYPED
        counting.document.version = 2
        await _event(counting.handlers, lsp.TEXT_DOCUMENT_DID_CHANGE, counting.uri)
        await _until(lambda: _tags(counting.model, counting.path) == ["rfc9000:12.4"])

        counting.server.workspace.text_documents = {}
        _event(counting.handlers, lsp.TEXT_DOCUMENT_DID_CLOSE, counting.uri)
        await _background_work()

        assert _tags(counting.model, counting.path) == ["rfc9000:17.2"]
        assert self._report(counting) == {}

    @pytest.mark.asyncio
    async def test_the_sidecars_coverage_counts_the_unsaved_text_and_names_it(
        self, counting
    ):
        from ivy_lsp.mcp.server import create_mcp_app

        with open(os.path.join(counting.root, "test_requirements.yaml"), "w") as f:
            f.write(COUNTED_MANIFEST)
        await self._open_with(counting, TYPED, version=3)
        app = create_mcp_app(ToolContext.from_lsp_server(counting.server))

        result = await app.call_tool("ivy_coverage", {"mode": "matrix", "max_items": 0})

        data = json.loads(extract_text(result))
        covered = {row["id"]: row["covered"] for row in data["matrix"]}
        assert covered == {"rfc9000:17.2": False, "rfc9000:12.4": True}
        assert data["unsaved_documents"] == [{"path": "doc.ivy", "version": 3}]
        assert any("unsaved text of doc.ivy (version 3)" in w for w in data["warnings"])


class TestRowsFromAStoredIndexAreComparedWithTheDisk:
    """A stored index's rows are vouched for by its manifest's digest of the file.

    A stored model keeps no record of the text its rows were made from; the
    manifest written beside it does. A file the manifest has no digest for is
    never named: nothing says which text its rows came from.
    """

    @staticmethod
    def _load(tmp_path, recorded: bool):
        """Start from a stored index of one file; return its path and pipeline."""
        import pickle

        from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel
        from ivy_lsp.infra.utils.hashing import file_sha256
        from ivy_lsp.lsp.offline_index_loader import populate_from_offline_index

        root = os.path.realpath(tmp_path)
        path = os.path.join(root, "doc.ivy")
        with open(path, "w") as f:
            f.write(ON_DISK)
        parser = MagicMock()
        parser.parse.return_value = parser_session.ParseResult()

        def pipeline_over(model: SemanticModel) -> AnalysisPipeline:
            return AnalysisPipeline(
                model=model,
                parser_adapter=parser,
                enrichment_adapter=NullAstEnrichmentAdapter(),
                compiler_adapter=NullCompilerAdapter(),
            )

        built = SemanticModel()
        pipeline_over(built).run_tier1(ON_DISK, path)
        meta = {"sha256": file_sha256(path)} if recorded else {}
        stored = SimpleNamespace(
            index_dir=os.path.join(root, ".ivy-index"),
            manifest={"files": {"doc.ivy": meta}},
            symbols={},
            includes=SimpleNamespace(to_edges=dict),
            exports={},
            requirement_graph=None,
            semantic_model=pickle.loads(pickle.dumps(built)),
        )
        model = populate_from_offline_index(
            SimpleNamespace(protocol_indexes={"p": stored}),
            MagicMock(),
            requirement_graph=ScopedRequirementModel(),
        )
        assert _tags(model, path) == ["rfc9000:17.2"]
        return path, pipeline_over(model)

    def test_an_unchanged_file_is_not_named(self, tmp_path):
        _path, pipeline = self._load(tmp_path, recorded=True)

        assert pipeline.counted_text_off_disk() == []

    def test_a_file_changed_since_the_index_was_built_is_named(self, tmp_path):
        path, pipeline = self._load(tmp_path, recorded=True)
        with open(path, "w") as f:
            f.write(TYPED)

        assert pipeline.counted_text_off_disk() == [path]

    def test_a_file_the_manifest_has_no_digest_for_is_never_named(self, tmp_path):
        path, pipeline = self._load(tmp_path, recorded=False)
        with open(path, "w") as f:
            f.write(TYPED)

        assert pipeline.counted_text_off_disk() == []


class TestAnOpenDuringSetUpIsCheckedAgainstTheDisk:
    """A document opened before set-up knew the workspace is noted once set-up ends.

    While set-up runs there is no workspace context, so an open cannot note
    its unsaved text. The replay that follows set-up notes it, so a later
    close still gives the semantic model the disk text back.
    """

    @pytest.fixture
    def setting_up(self, tmp_path):
        """A server still setting up, without a workspace context, over one file."""
        root = os.path.realpath(tmp_path)
        path = os.path.join(root, "doc.ivy")
        with open(path, "w") as f:
            f.write(ON_DISK)
        indexer, _script = _make_indexer()
        server, handlers, replay = _server_in_set_up(indexer=indexer)
        server.workspace_context = None
        document = server.workspace.get_text_document.return_value
        document.source = TYPED
        server.workspace.text_documents = _open_as(document, "file://" + path)
        model = SemanticModel()
        parser = MagicMock()
        parser.parse.return_value = parser_session.ParseResult()
        server.semantic_model = model
        pipeline = AnalysisPipeline(
            model=model,
            parser_adapter=parser,
            enrichment_adapter=NullAstEnrichmentAdapter(),
            compiler_adapter=NullCompilerAdapter(),
        )
        return SimpleNamespace(
            server=server,
            handlers=handlers,
            replay=replay,
            indexer=indexer,
            pipeline=pipeline,
            model=model,
            overlay=UnsavedOverlay(),
            path=path,
            uri="file://" + path,
        )

    @staticmethod
    async def _open_then_end_set_up(setting_up, pipeline) -> None:
        """Open during set-up, end set-up with *pipeline*, and run the replay."""
        await _open(setting_up.handlers, setting_up.uri)
        setting_up.server.workspace_context = SimpleNamespace(
            unsaved_overlay=setting_up.overlay
        )
        _end_set_up(setting_up.server, setting_up.indexer, pipeline)
        await _replay_from_set_up_thread(setting_up.replay)

    @pytest.mark.asyncio
    async def test_the_replay_notes_its_unsaved_text(self, setting_up):
        await self._open_then_end_set_up(setting_up, setting_up.pipeline)

        assert setting_up.overlay.unsaved_paths() == {setting_up.path}

    @pytest.mark.asyncio
    async def test_it_is_noted_when_set_up_ended_without_the_pipeline(self, setting_up):
        await self._open_then_end_set_up(setting_up, None)

        assert setting_up.overlay.unsaved_paths() == {setting_up.path}

    @pytest.mark.asyncio
    async def test_a_document_whose_text_is_the_disks_is_not_noted(self, setting_up):
        setting_up.server.workspace.get_text_document.return_value.source = ON_DISK

        await self._open_then_end_set_up(setting_up, setting_up.pipeline)

        assert setting_up.overlay.unsaved_paths() == set()

    @pytest.mark.asyncio
    async def test_a_later_close_gives_the_model_the_disk_text_back(self, setting_up):
        await self._open_then_end_set_up(setting_up, setting_up.pipeline)
        await _until(
            lambda: _tags(setting_up.model, setting_up.path) == ["rfc9000:12.4"]
        )

        _event(setting_up.handlers, lsp.TEXT_DOCUMENT_DID_CLOSE, setting_up.uri)
        await _background_work()

        assert _tags(setting_up.model, setting_up.path) == ["rfc9000:17.2"]
