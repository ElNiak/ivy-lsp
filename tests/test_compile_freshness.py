"""A compile result is checked against its own file, and ordered by when it was asked.

A compile whose text was its file's on disk at submission is stale when the file
no longer holds that text at delivery, so an older compile that delivers during
a newer save gives the requirement graph nothing. Of two submissions of one
file, the one asked for later wins: an older one that would register after it,
or a cache hit asked for before it, is delivered ``superseded`` on a thread of
its own and compiles nothing. Every delivered result carries its
``submission_order``.

The subprocess is faked with the compile-queue tests' harness; the files are
real files under ``tmp_path``. Each save runs as the publisher runs it: the
editor has written the disk, the file is re-indexed, then analysed. A closure
walk is held by wrapping the manager's public ``include_closure_digest``.
"""

from __future__ import annotations

import dataclasses
import logging
import threading
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import pytest

from ivy_lsp.core.adapters.compiler_adapter import CompilerAdapter
from ivy_lsp.core.adapters.null_adapter import NullAstEnrichmentAdapter
from ivy_lsp.core.analysis.requirement_graph import RequirementGraph
from ivy_lsp.core.compilation import compiler_manager as cm
from ivy_lsp.core.compilation.ir import ActionIR, CompiledModuleIR
from ivy_lsp.core.parsing.parser_session import ParseResult
from ivy_lsp.core.semantic import analysis_pipeline as ap
from ivy_lsp.core.semantic.analysis_pipeline import AnalysisPipeline
from ivy_lsp.core.semantic.model import SemanticModel
from ivy_lsp.infra.config import reset_config
from tests.helpers.bulk_compile import (
    AwaitedNotifications,
    BulkSubmitter,
    bulk_records,
    finished_records,
    until,
)
from tests.helpers.clocks import WallClock
from tests.helpers.compile_queue import (
    WAIT,
    ParentConn,
    ResultCollector,
    compile_queue,
    join_waiters,
    on_disk,
    wait_started,
)
from tests.helpers.log_records import without_session_notice
from tests.helpers.null_parser import NullParserAdapter

pytestmark = pytest.mark.unit

LIB = "#lang ivy1.7\ntype l\n"
# Tests (they export), so each save compiles them.
OLD = "#lang ivy1.7\ninclude lib\nexport action b\n"
NEW = "#lang ivy1.7\ninclude lib\nexport action a\n"
UNDECODABLE = b"#lang ivy1.7\n\xff\xfe\n"  # not UTF-8


@pytest.fixture(autouse=True)
def _window_of_four(monkeypatch):
    """Every bulk run here keeps at most four submissions outstanding."""
    monkeypatch.setenv("IVY_LSP_COMPILE_BULK_WINDOW", "4")
    reset_config()


# -- holding a walk, and the callers it blocks -------------------------------


class _Walk:
    """One held closure walk: it blocks until the test releases it."""

    def __init__(self) -> None:
        self.entered = threading.Event()
        self.released = threading.Event()

    def wait_entered(self) -> None:
        assert self.entered.wait(WAIT), "the held walk never started"

    def release(self) -> None:
        self.released.set()


class _Caller:
    """Runs *fn* on a thread of its own, as a caller whose walk is held."""

    def __init__(self, fn: Callable[[], Any], name: str) -> None:
        self.result: Any = None
        self.error: Optional[BaseException] = None
        self.thread = threading.Thread(target=self._run, args=(fn,), name=name)
        self.thread.daemon = True
        self.thread.start()

    def _run(self, fn: Callable[[], Any]) -> None:
        try:
            self.result = fn()
        except BaseException as exc:  # re-raised by join()
            self.error = exc

    def join(self) -> Any:
        """Wait for the call to return; return its result or raise its error."""
        self.thread.join(WAIT)
        assert not self.thread.is_alive(), f"{self.thread.name} never returned"
        if self.error is not None:
            raise self.error
        return self.result


class _Holds:
    """Holds chosen closure walks of a text, and runs the callers they block.

    ``unwinding()`` releases every walk and joins every caller on its way out,
    inside the harness, so nothing held outlives the fakes it runs under.
    """

    def __init__(self) -> None:
        self._real = cm.include_closure_digest
        self._lock = threading.Lock()
        # Per text, in arming order: [walks of it still to let through, walk].
        self._armed: Dict[str, List[List[Any]]] = defaultdict(list)
        self._walks: List[_Walk] = []
        self._callers: List[_Caller] = []

    def walk(self, text: str, skip: int = 0) -> _Walk:
        """Hold the walk of *text* that follows *skip* more walks of it."""
        held = _Walk()
        with self._lock:
            self._armed[text].append([skip, held])
            self._walks.append(held)
        return held

    def call(self, fn: Callable[[], Any], name: str) -> _Caller:
        caller = _Caller(fn, name)
        self._callers.append(caller)
        return caller

    @contextmanager
    def unwinding(self):
        try:
            yield
        finally:
            for held in self._walks:
                held.release()
            for caller in self._callers:
                caller.thread.join(WAIT)

    def closure_digest(self, top_text, compile_dir, *, filename="<string>", memo=None):
        held = None
        with self._lock:
            pending = self._armed.get(top_text)
            if pending:
                if pending[0][0] == 0:
                    held = pending.pop(0)[1]
                else:
                    pending[0][0] -= 1
        if held is not None:
            held.entered.set()
            held.released.wait(WAIT)
        return self._real(top_text, compile_dir, filename=filename, memo=memo)


@pytest.fixture
def holds(monkeypatch) -> _Holds:
    walks = _Holds()
    monkeypatch.setattr(cm, "include_closure_digest", walks.closure_digest)
    return walks


# -- the files, the graph, the pipeline and a save ---------------------------


class _CountingGraph(RequirementGraph):
    """The real requirement graph, which counts every action offered to it."""

    def __init__(self) -> None:
        super().__init__()
        self.offered: List[str] = []

    def record_compile_found(self, test_file, order, actions) -> bool:
        self.offered.extend(actions)
        return super().record_compile_found(test_file, order, actions)


def _workspace(tmp_path, text: str = OLD) -> str:
    """Write ``lib.ivy`` and a top holding *text*; return the top's path."""
    (tmp_path / "lib.ivy").write_text(LIB)
    top = tmp_path / "top.ivy"
    top.write_text(text)
    return str(top)


def _compiled(filepath: str, *actions: str, duration: float = 0.0):
    """A success holding *actions*, as the compile child sends it."""
    return CompiledModuleIR(
        success=True,
        source_file=filepath,
        actions={name: ActionIR(name=name) for name in actions},
        compile_duration=duration,
    )


def _pipeline(mgr, graph, notify=None) -> AnalysisPipeline:
    return AnalysisPipeline(
        model=SemanticModel(),
        parser_adapter=NullParserAdapter(),
        enrichment_adapter=NullAstEnrichmentAdapter(),
        compiler_adapter=CompilerAdapter(mgr),
        compiler_manager=mgr,
        graph_provider=lambda: graph,
        notification_callback=notify,
    )


def _save(pipeline: AnalysisPipeline, graph, top: str, text: str) -> None:
    """Save *text* as the publisher does: the disk write, the re-index, the analysis."""
    Path(top).write_text(text)
    graph.add_file_requirements(top, [])
    pipeline.analyze(text, top, "save")


def _rows(pipeline: AnalysisPipeline) -> List[tuple]:
    return [
        (row["file"], row["success"], row["marker"])
        for row in pipeline.get_tier3_file_results()
    ]


# -- an older compile delivering during a newer save -------------------------


def test_an_older_on_save_compile_delivered_during_a_newer_save_gives_nothing(
    tmp_path, holds
):
    top = _workspace(tmp_path)
    graph = _CountingGraph()
    with compile_queue(timeout=5.0) as (mgr, h), holds.unwinding():
        pipeline = _pipeline(mgr, graph)
        h.plan(top, payload=_compiled(top, "old.b"))  # runs until finished
        _save(pipeline, graph, top, OLD)
        wait_started(h, top)

        # The newer save has written the disk and re-indexed the file; its
        # compile is still in its first walk, so it has not registered.
        h.plan(top, finish_after=0.0, payload=_compiled(top, "new.a"))
        first_walk = holds.walk(NEW)
        newer = holds.call(lambda: _save(pipeline, graph, top, NEW), "save-new")
        first_walk.wait_entered()

        h.procs_for(top)[0].channel.finish()
        join_waiters()
        assert graph.actions == {}
        assert _rows(pipeline) == []

        first_walk.release()
        newer.join()
        join_waiters()
    assert set(graph.actions) == {"/new.a"}
    assert _rows(pipeline) == [(top, True, None)]


def test_an_older_bulk_compile_delivered_during_a_newer_save_counts_stale(
    tmp_path, holds
):
    top = _workspace(tmp_path)
    graph = _CountingGraph()
    notes = AwaitedNotifications()
    with compile_queue(timeout=5.0) as (mgr, h), holds.unwinding():
        pipeline = _pipeline(mgr, graph, notes)
        h.plan(top, payload=_compiled(top, "old.b"))  # runs until finished
        with bulk_records() as records:
            BulkSubmitter(pipeline, [top]).join()
            wait_started(h, top)

            h.plan(top, finish_after=0.0, payload=_compiled(top, "new.a"))
            first_walk = holds.walk(NEW)
            newer = holds.call(lambda: _save(pipeline, graph, top, NEW), "save-new")
            first_walk.wait_entered()

            h.procs_for(top)[0].channel.finish()
            notes.wait_finals()
            assert graph.actions == {}

            first_walk.release()
            newer.join()
            join_waiters()

    (rec,) = finished_records(records)
    assert (rec["data"]["succeeded"], rec["data"]["by_cause"]) == (0, {"stale": 1})
    assert set(graph.actions) == {"/new.a"}


# -- an older compile already finished when a newer save registers -----------


@pytest.mark.parametrize("content", ["changed", "same"])
@pytest.mark.parametrize("shape", ["in-second-walk", "result-sent"])
def test_an_older_compile_finished_before_a_newer_save_is_judged_by_its_content(
    tmp_path, holds, monkeypatch, shape, content
):
    newer_text, newer_action = (
        (NEW, "new.a") if content == "changed" else (OLD, "old.b")
    )
    top = _workspace(tmp_path)
    graph = _CountingGraph()
    received = threading.Event()
    real_recv = ParentConn.recv

    def recv_after_its_gate(conn):
        # Between the child's result and the waiter's look at its marker.
        gate = getattr(conn.channel, "recv_gate", None)
        if gate is not None:
            received.set()
            gate.wait(WAIT)
        return real_recv(conn)

    monkeypatch.setattr(ParentConn, "recv", recv_after_its_gate)
    # Each save's row reads its duration from when it was asked.
    clock = WallClock(100.0)
    monkeypatch.setattr(ap, "time", clock)
    recv_gate = threading.Event()
    with compile_queue(timeout=5.0) as (mgr, h), holds.unwinding():
        pipeline = _pipeline(mgr, graph)
        older = {"payload": _compiled(top, "old.b")}
        if shape == "result-sent":
            older["recv_gate"] = recv_gate
        h.plan(top, **older)
        _save(pipeline, graph, top, OLD)
        wait_started(h, top)
        clock.now = 200.0

        try:
            if shape == "in-second-walk":
                # Its first walk has run: the next walk of its text is its second.
                second_walk = holds.walk(OLD)
                h.procs_for(top)[0].channel.finish()
                second_walk.wait_entered()
                h.plan(top, finish_after=0.0, payload=_compiled(top, newer_action))
                _save(pipeline, graph, top, newer_text)
                until(lambda: _rows(pipeline), "the newer save's result never landed")
                second_walk.release()
            else:
                h.procs_for(top)[0].channel.finish()
                assert received.wait(WAIT), "the older compile's result was never read"
                h.plan(top, finish_after=0.0, payload=_compiled(top, newer_action))
                # It registers while the older compile still holds the slot.
                _save(pipeline, graph, top, newer_text)
                recv_gate.set()
            join_waiters()
        finally:
            recv_gate.set()

    assert _rows(pipeline) == [(top, True, None)]
    # The newer save's row: the older one's would read 100.0.
    assert [row["duration"] for row in pipeline.get_tier3_file_results()] == [0.0]
    if content == "changed":
        # Stale: nothing taken from it, nothing recorded.
        assert set(graph.actions) == {"/new.a"}
        assert graph.offered == ["/new.a"]
    else:
        # Kept: both enrichments ran, and they agree.
        assert set(graph.actions) == {"/old.b"}
        assert Counter(graph.offered) == {"/old.b": 2}


# -- the submission asked for first registers last ---------------------------


def test_an_older_submission_registering_after_a_newer_one_is_withdrawn(
    tmp_path, holds
):
    top = _workspace(tmp_path)
    got = ResultCollector()
    with compile_queue(timeout=5.0) as (mgr, h), holds.unwinding():
        first_walk = holds.walk(OLD)
        asked_first = holds.call(
            lambda: mgr.compile_async(OLD, top, got.callback("first")), "asks-first"
        )
        first_walk.wait_entered()
        mgr.compile_async(NEW, top, got.callback("later"))  # registers; runs
        wait_started(h, top)

        first_walk.release()
        asked_first.join()
        later_channel, first_channel = (p.channel for p in h.procs_for(top))
        assert later_channel.killed is False

        first = got.one("first")
        assert (first.success, first.cause, first.marker) == (False, None, "superseded")
        assert first.errors == ("Compilation superseded before it started",)
        assert first_channel.start_count == 0

        later_channel.finish()
        later = got.one("later")
        assert later.success is True
        assert later_channel.start_count == 1


def test_the_row_keeps_the_later_asked_save_when_the_earlier_registers_last(
    tmp_path, holds
):
    top = _workspace(tmp_path)
    graph = _CountingGraph()
    with compile_queue(timeout=5.0) as (mgr, h), holds.unwinding():
        pipeline = _pipeline(mgr, graph)
        first_walk = holds.walk(OLD)
        earlier = holds.call(lambda: _save(pipeline, graph, top, OLD), "save-old")
        first_walk.wait_entered()

        h.plan(top, payload=_compiled(top, "new.a"))  # runs until finished
        _save(pipeline, graph, top, NEW)
        wait_started(h, top)
        # What the earlier save would compile, if it ever started.
        h.plan(top, finish_after=0.0, payload=_compiled(top, "old.b"))

        first_walk.release()
        earlier.join()
        h.procs_for(top)[0].channel.finish()
        join_waiters()
    assert _rows(pipeline) == [(top, True, None)]
    assert set(graph.actions) == {"/new.a"}


# -- the wall clock steps back between two saves -----------------------------


def test_the_row_follows_the_later_asked_save_when_the_wall_clock_steps_back(
    tmp_path, monkeypatch
):
    clock = WallClock(200.0)
    monkeypatch.setattr(ap, "time", clock)
    top = _workspace(tmp_path)
    graph = _CountingGraph()
    with compile_queue(timeout=5.0) as (mgr, h):
        pipeline = _pipeline(mgr, graph)
        h.plan(top, payload=_compiled(top, "old.b"))  # runs until superseded
        _save(pipeline, graph, top, OLD)
        wait_started(h, top)

        clock.now = 100.0
        h.plan(top, finish_after=0.0, payload=_compiled(top, "new.a"))
        _save(pipeline, graph, top, NEW)
        join_waiters()
    # Whichever result arrives last, the earlier save's superseded record
    # never replaces the later save's success.
    assert _rows(pipeline) == [(top, True, None)]
    assert set(graph.actions) == {"/new.a"}


# -- a compile of text the disk did not hold ---------------------------------


@pytest.mark.parametrize("disk", ["other-text", "undecodable", "absent"])
def test_a_compile_of_text_the_disk_did_not_hold_is_never_checked_against_it(
    tmp_path, disk
):
    # An overlay compile, as the MCP process's and the sidecar's managers run.
    (tmp_path / "lib.ivy").write_text(LIB)
    path = tmp_path / "top.ivy"
    if disk == "other-text":
        path.write_text(OLD)
    elif disk == "undecodable":
        path.write_bytes(UNDECODABLE)
    top = str(path)
    got = ResultCollector()
    with compile_queue(timeout=5.0) as (mgr, h):
        mgr.compile_async(NEW, top, got.callback("overlay"))
        wait_started(h, top)
        path.write_text("#lang ivy1.7\ninclude lib\nexport action c\n")
        h.procs_for(top)[0].channel.finish()
        overlay = got.one("overlay")
    assert (overlay.success, overlay.closure_changed) == (True, False)


@pytest.mark.parametrize("delivery", ["removed", "undecodable"])
def test_a_file_held_at_submission_that_cannot_be_read_at_delivery_has_moved(
    tmp_path, delivery
):
    top = _workspace(tmp_path, NEW)
    got = ResultCollector()
    with compile_queue(timeout=5.0) as (mgr, h):
        mgr.compile_async(NEW, top, got.callback("held"))
        wait_started(h, top)
        if delivery == "removed":
            Path(top).unlink()
        else:
            Path(top).write_bytes(UNDECODABLE)
        h.procs_for(top)[0].channel.finish()
        result = got.one("held")
    assert (result.success, result.closure_changed) == (True, True)


# -- a file with CRLF line ends ----------------------------------------------

CRLF = b"#lang ivy1.7\r\ninclude lib\r\nexport action a\r\n"
CRLF_EDITED = b"#lang ivy1.7\r\ninclude lib\r\nexport action c\r\n"


@pytest.mark.parametrize("edited", [False, True], ids=["unchanged", "edited"])
@pytest.mark.parametrize("read", ["buffer", "text-mode"])
def test_a_crlf_file_is_compared_as_its_submitter_read_it(tmp_path, read, edited):
    (tmp_path / "lib.ivy").write_text(LIB)
    path = tmp_path / "top.ivy"
    path.write_bytes(CRLF)
    top = str(path)
    if read == "buffer":
        source = CRLF.decode()  # the client's buffer keeps the line ends
        assert "\r\n" in source
    else:
        with open(top) as f:  # as the bulk run reads a file
            source = f.read()
        assert "\r" not in source
    got = ResultCollector()
    with compile_queue(timeout=5.0) as (mgr, h):
        mgr.compile_async(source, top, got.callback("crlf"))
        wait_started(h, top)
        if edited:
            path.write_bytes(CRLF_EDITED)
        h.procs_for(top)[0].channel.finish()
        result = got.one("crlf")
    assert result.success is True
    assert result.closure_changed is edited


# -- a withdrawn bulk submission ---------------------------------------------


def test_a_withdrawn_bulk_submission_counts_stale_and_stays_out_of_the_mean(
    tmp_path, holds
):
    top = _workspace(tmp_path)
    ok = on_disk(tmp_path, "ok.ivy", "#lang ivy1.7\ntype k\n")
    later = on_disk(tmp_path, "later.ivy", "#lang ivy1.7\ntype z\n")
    graph = _CountingGraph()
    notes = AwaitedNotifications()
    with compile_queue(timeout=5.0, max_concurrent=2) as (mgr, h), holds.unwinding():
        pipeline = _pipeline(mgr, graph, notes)
        h.plan(ok, finish_after=0.0, payload=_compiled(ok, duration=1.0))
        # The run's estimate walks the file first; the next walk is its
        # submission's first.
        first_walk = holds.walk(OLD, skip=1)
        with bulk_records() as records:
            run = BulkSubmitter(pipeline, [ok, top])
            first_walk.wait_entered()
            h.plan(top, finish_after=0.0, payload=_compiled(top, "new.a"))
            _save(pipeline, graph, top, NEW)
            # What the bulk submission would compile, if it ever started.
            h.plan(top, finish_after=0.0, payload=_compiled(top, duration=5.0))

            first_walk.release()
            run.join()
            notes.wait_finals()
            # The next run's estimate reads the mean this one left.
            h.plan(later, finish_after=0.0)
            BulkSubmitter(pipeline, [later]).join()
            notes.wait_finals(2)

    first, _ = finished_records(records)
    assert first["data"]["by_cause"] == {"stale": 1}
    assert (first["data"]["succeeded"], first["data"]["cache_hits"]) == (1, 0)
    estimate = notes.finals[1].estimate
    assert (estimate["perFileSeconds"], estimate["basis"]) == (1.0, "measured")


# -- a cache hit takes an order ----------------------------------------------


def _stored(mgr, h, top: str, text: str = OLD, **payload: Any) -> CompiledModuleIR:
    """Compile *text* for *top* at once; the manager stores its result."""
    h.plan(top, finish_after=0.0, **payload)
    ir = mgr.compile_sync(text, top)
    assert ir.success is True
    return ir


def test_a_cache_hit_asked_before_a_registered_newer_submission_withdraws_itself(
    tmp_path, holds
):
    top = _workspace(tmp_path)
    got = ResultCollector()
    with compile_queue(timeout=5.0, cache_ttl=600.0) as (mgr, h), holds.unwinding():
        _stored(mgr, h, top)
        first_walk = holds.walk(OLD)
        hit = holds.call(
            lambda: mgr.compile_async(OLD, top, got.callback("hit")), "asks-first"
        )
        first_walk.wait_entered()
        mgr.compile_async(NEW, top, got.callback("later"))  # registers; runs
        wait_started(h, top, index=1)

        first_walk.release()
        hit.join()
        later_channel = h.procs_for(top)[1].channel
        assert later_channel.killed is False

        withdrawn = got.one("hit")
        assert (withdrawn.success, withdrawn.marker) == (False, "superseded")
        assert withdrawn.errors == ("Compilation superseded before it started",)

        later_channel.finish()
        assert got.one("later").success is True
    assert len(h.procs_for(top)) == 2


@pytest.mark.parametrize("asked_first", ["cache-hit", "compile"])
def test_compile_sync_returns_the_superseded_result_of_its_withdrawal(
    tmp_path, holds, asked_first
):
    top = _workspace(tmp_path)
    got = ResultCollector()
    with compile_queue(timeout=5.0, cache_ttl=600.0) as (mgr, h), holds.unwinding():
        if asked_first == "cache-hit":
            _stored(mgr, h, top)
        later_index = len(h.procs_for(top))
        first_walk = holds.walk(OLD)
        call = holds.call(lambda: mgr.compile_sync(OLD, top), "asks-first")
        first_walk.wait_entered()
        mgr.compile_async(NEW, top, got.callback("later"))  # registers; runs
        wait_started(h, top, index=later_index)
        # What the first call would compile, if it ever started.
        h.plan(top, finish_after=0.0)

        first_walk.release()
        withdrawn = call.join()
        assert (withdrawn.success, withdrawn.marker) == (False, "superseded")
        assert withdrawn.errors == ("Compilation superseded before it started",)
        assert h.procs_for(top)[later_index].channel.killed is False


def test_a_cache_hit_whose_file_moved_during_its_walk_is_delivered_changed(
    tmp_path, holds
):
    top = _workspace(tmp_path)
    got = ResultCollector()
    with compile_queue(timeout=5.0, cache_ttl=600.0) as (mgr, h), holds.unwinding():
        _stored(mgr, h, top)
        first_walk = holds.walk(OLD)
        hit = holds.call(lambda: mgr.compile_async(OLD, top, got.callback("hit")), "c")
        first_walk.wait_entered()
        Path(top).write_text(NEW)  # a newer save's disk write

        first_walk.release()
        hit.join()
        ((_, served, thread),) = got.of("hit")
        assert thread == "c"  # served, on the calling thread
        assert (served.success, served.closure_changed) == (True, True)

        # The entry itself is untouched: the old text is still served.
        again = mgr.compile_sync(OLD, top)
    assert (again.success, again.closure_changed) == (True, False)
    assert len(h.procs_for(top)) == 1


def test_an_on_save_cache_hit_whose_file_moved_records_and_enriches_nothing(
    tmp_path, holds
):
    top = _workspace(tmp_path)
    graph = _CountingGraph()
    with compile_queue(timeout=5.0, cache_ttl=600.0) as (mgr, h), holds.unwinding():
        _stored(mgr, h, top, payload=_compiled(top, "old.b"))
        pipeline = _pipeline(mgr, graph)
        first_walk = holds.walk(OLD)
        save = holds.call(lambda: _save(pipeline, graph, top, OLD), "save-old")
        first_walk.wait_entered()
        # A newer save writes the disk and re-indexes the file before its
        # compile registers.
        Path(top).write_text(NEW)
        graph.add_file_requirements(top, [])

        first_walk.release()
        save.join()
        assert _rows(pipeline) == []
        assert graph.actions == {}

        again = mgr.compile_sync(OLD, top)
    assert again.success is True
    assert len(h.procs_for(top)) == 1  # still served from the cache


def test_an_on_save_cache_hit_whose_callback_raises_leaves_the_save_its_tier2_result(
    tmp_path, caplog
):
    top = _workspace(tmp_path)

    def no_graph():
        raise RuntimeError("Simulated graph failure")

    with compile_queue(timeout=5.0, cache_ttl=600.0) as (mgr, h):
        _stored(mgr, h, top, payload=_compiled(top, "old.b"))
        pipeline = AnalysisPipeline(
            model=SemanticModel(),
            parser_adapter=NullParserAdapter(),
            enrichment_adapter=NullAstEnrichmentAdapter(),
            compiler_adapter=CompilerAdapter(mgr),
            compiler_manager=mgr,
            graph_provider=no_graph,
        )
        handed = ParseResult(ast=None, errors=[], success=False, filename=top)
        # The hit is served, and its callback runs, on this thread: the save's.
        with caplog.at_level(logging.WARNING, logger=ap.logger.name):
            got = pipeline.analyze(OLD, top, "save", parse_result=handed)
        state = pipeline.get_pipeline_state()

    assert got is handed
    assert (state["tier3Running"], state["tier3CurrentFile"]) == (False, None)
    records = without_session_notice(caplog.records)
    warnings = [r for r in records if r.levelno >= logging.WARNING]
    assert len(warnings) == 1
    assert top in warnings[0].getMessage()
    assert warnings[0].exc_info is not None
    assert len(h.procs_for(top)) == 1  # served from the cache


def test_a_bulk_cache_hit_whose_file_moved_counts_stale_and_a_cache_hit(
    tmp_path, holds
):
    top = _workspace(tmp_path)
    ok = on_disk(tmp_path, "ok.ivy", "#lang ivy1.7\ntype k\n")
    later = on_disk(tmp_path, "later.ivy", "#lang ivy1.7\ntype z\n")
    graph = _CountingGraph()
    notes = AwaitedNotifications()
    with compile_queue(timeout=5.0, cache_ttl=600.0) as (mgr, h), holds.unwinding():
        _stored(mgr, h, top, payload=_compiled(top, "old.b", duration=5.0))
        pipeline = _pipeline(mgr, graph, notes)
        h.plan(ok, finish_after=0.0, payload=_compiled(ok, duration=1.0))
        # The run's estimate walks the file first; the next walk is its
        # submission's first.
        first_walk = holds.walk(OLD, skip=1)
        with bulk_records() as records:
            run = BulkSubmitter(pipeline, [ok, top])
            first_walk.wait_entered()
            Path(top).write_text(NEW)  # a newer save's disk write

            first_walk.release()
            run.join()
            notes.wait_finals()
            h.plan(later, finish_after=0.0)
            BulkSubmitter(pipeline, [later]).join()
            notes.wait_finals(2)

    first, _ = finished_records(records)
    assert first["data"]["by_cause"] == {"stale": 1}
    assert (first["data"]["succeeded"], first["data"]["cache_hits"]) == (1, 1)
    assert graph.actions == {}
    estimate = notes.finals[1].estimate
    assert (estimate["perFileSeconds"], estimate["basis"]) == (1.0, "measured")


# -- every delivered result carries its order --------------------------------


def test_every_delivered_result_carries_its_order_in_asking_order(tmp_path, holds):
    # A stall's order is checked by the compile-queue tests' stall test, which
    # holds the stall budgets it needs.
    a = on_disk(tmp_path, "a.ivy", "#lang ivy1.7\ntype a\n")
    b, c = str(tmp_path / "b.ivy"), str(tmp_path / "c.ivy")
    asked_first, asked_later = "#lang ivy1.7\ntype b\n", "#lang ivy1.7\ntype b2\n"
    got = ResultCollector()
    with compile_queue(timeout=5.0, cache_ttl=600.0) as (mgr, h), holds.unwinding():
        h.plan(a, finish_after=0.0)
        mgr.compile_async("#lang ivy1.7\ntype a\n", a, got.callback("compile"))
        compiled = got.one("compile")
        mgr.compile_async("#lang ivy1.7\ntype a\n", a, got.callback("hit"))
        ((_, hit, _),) = got.of("hit")

        # Withdrawn although the later submission has already been delivered.
        first_walk = holds.walk(asked_first)
        withdrawal = holds.call(
            lambda: mgr.compile_async(asked_first, b, got.callback("withdrawn")),
            "asks-first",
        )
        first_walk.wait_entered()
        h.plan(b, finish_after=0.0)
        mgr.compile_async(asked_later, b, got.callback("later"))
        later = got.one("later")
        first_walk.release()
        withdrawal.join()
        withdrawn = got.one("withdrawn")

        h.plan(c, finish_after=0.0, payload=EOFError())
        mgr.compile_async("#lang ivy1.7\ntype c\n", c, got.callback("crash"))
        crashed = got.one("crash")
        stored = mgr.get_cached(a)

    assert (hit.success, withdrawn.marker, later.success, crashed.cause) == (
        True,
        "superseded",
        True,
        "crashed",
    )
    orders = [r.submission_order for r in (compiled, hit, withdrawn, later, crashed)]
    assert None not in orders
    assert all(first < second for first, second in zip(orders, orders[1:])), orders
    # Never stored with the entry.
    assert stored.submission_order is None
    assert stored == dataclasses.replace(compiled, submission_order=None)


# -- the DEBUG line names both causes ----------------------------------------


@pytest.mark.parametrize("path", ["on-save", "bulk"])
def test_a_result_stale_only_by_its_file_on_disk_names_the_disk_at_debug(
    tmp_path, caplog, path
):
    top = _workspace(tmp_path)
    graph = _CountingGraph()
    with compile_queue(timeout=5.0) as (mgr, h):
        pipeline = _pipeline(mgr, graph)
        h.plan(top, payload=_compiled(top, "old.b"))  # runs until finished
        with caplog.at_level(logging.DEBUG, logger=ap.logger.name):
            if path == "on-save":
                _save(pipeline, graph, top, OLD)
            else:
                BulkSubmitter(pipeline, [top]).join()
            wait_started(h, top)
            # The file on disk moves; its include closure does not.
            Path(top).write_text(NEW)
            h.procs_for(top)[0].channel.finish()
            join_waiters()

    assert any(
        r.levelno == logging.DEBUG
        and top in r.getMessage()
        and "its include closure or its file on disk changed while it compiled"
        in r.getMessage()
        for r in caplog.records
    )
