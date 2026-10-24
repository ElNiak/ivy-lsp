"""A cached compile is served only while its include closure is unchanged.

The include closure is the files one compile reads: the file and every file
its includes reach, resolved as the compiler resolves them, in the compile's
directory and then Ivy's standard library for the file's language version.
The subprocess is faked with the compile-queue tests' harness; the closure
files are real files under ``tmp_path``.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import Counter

import ivy.ivy_utils as ivy_utils
import pytest
from test_compile_queue_manager import (
    WAIT,
    _as_stored,
    _Collector,
    _join_waiters,
    _queue,
    _wait_started,
)

from ivy_lsp.core.adapters.compiler_adapter import CompilerAdapter
from ivy_lsp.core.adapters.null_adapter import NullAstEnrichmentAdapter
from ivy_lsp.core.analysis.requirement_graph import RequirementGraph
from ivy_lsp.core.compilation import compiler_manager as cm
from ivy_lsp.core.compilation.ir import ActionIR, CompiledModuleIR
from ivy_lsp.core.parsing import token_stream
from ivy_lsp.core.semantic.analysis_pipeline import AnalysisPipeline
from ivy_lsp.core.semantic.model import SemanticModel
from tests.helpers.null_parser import NullParserAdapter

pytestmark = pytest.mark.unit

TOP = "#lang ivy1.7\ninclude lib\ntype t\n"
LIB = "#lang ivy1.7\ntype l\n"
LIB_EDITED = "#lang ivy1.7\ntype l\ntype m\n"

# Ivy's own standard library tree, read here only to check the fixture's
# premise: recursion1.ivy exists for 1.7 alone, and it does not lex.
_STDLIB = os.path.join(os.path.dirname(os.path.abspath(ivy_utils.__file__)), "include")


def _workspace(tmp_path, top: str = TOP, lib: str = LIB) -> str:
    """Write ``top.ivy`` and ``lib.ivy`` under *tmp_path*; return the top's path."""
    (tmp_path / "lib.ivy").write_text(lib)
    path = tmp_path / "top.ivy"
    path.write_text(top)
    return str(path)


def _compile(mgr, harness, top: str, source: str = TOP) -> CompiledModuleIR:
    """Compile *source* for *top*; a process that starts finishes at once."""
    harness.plan(top, finish_after=0.0)
    ir = mgr.compile_sync(source, top)
    # A cache hit builds no process, so its plan is dropped here.
    harness.plans.pop(top, None)
    return ir


# -- an included file's bytes ------------------------------------------------


def test_an_included_files_edit_makes_the_next_compile_run_again(tmp_path):
    top = _workspace(tmp_path)
    with _queue(timeout=5.0, cache_ttl=600.0) as (mgr, h):
        first = _compile(mgr, h, top)
        # Unchanged closure: served.
        assert _as_stored(_compile(mgr, h, top)) == _as_stored(first)
        (tmp_path / "lib.ivy").write_text(LIB_EDITED)
        third = _compile(mgr, h, top)
    assert third is not first
    assert len(h.procs_for(top)) == 2


# -- a closure file that changes while its compile runs ----------------------


def test_an_include_edited_while_its_compile_runs_is_delivered_never_stored(
    tmp_path,
):
    top = _workspace(tmp_path)
    got = _Collector()
    with _queue(timeout=5.0) as (mgr, h):
        mgr.compile_async(TOP, top, got.callback("first"))
        _wait_started(h, top)
        (tmp_path / "lib.ivy").write_text(LIB_EDITED)
        h.procs_for(top)[0].channel.finish()
        first = got.one("first")
        _join_waiters()

        assert first.success is True  # delivered all the same
        assert mgr.get_stats()["cachedFiles"] == 0
        assert mgr.get_cached(top) is None
        again = _compile(mgr, h, top)
    assert again is not first
    assert len(h.procs_for(top)) == 2


def test_an_include_reverted_while_its_compile_runs_is_never_served_later(
    tmp_path,
):
    """Edited at submission, reverted before delivery: the result is not kept.

    The child may have read either version, so a result stored under the
    edited bytes' key would be served when the file reads that way again.
    """
    top = _workspace(tmp_path, lib=LIB_EDITED)
    got = _Collector()
    with _queue(timeout=5.0) as (mgr, h):
        mgr.compile_async(TOP, top, got.callback("first"))
        _wait_started(h, top)
        (tmp_path / "lib.ivy").write_text(LIB)  # reverted while it runs
        h.procs_for(top)[0].channel.finish()
        first = got.one("first")
        _join_waiters()
        assert mgr.get_stats()["cachedFiles"] == 0

        (tmp_path / "lib.ivy").write_text(LIB_EDITED)  # as at submission
        assert mgr.get_cached(top) is None
        again = _compile(mgr, h, top)
    assert again is not first
    assert len(h.procs_for(top)) == 2


# -- where each closure file is ----------------------------------------------


def test_a_repointed_symlink_to_identical_bytes_is_a_miss(tmp_path):
    for side in ("a", "b"):
        (tmp_path / side).mkdir()
        (tmp_path / side / "lib.ivy").write_text(LIB)
    link = tmp_path / "lib.ivy"
    link.symlink_to(tmp_path / "a" / "lib.ivy")
    top = tmp_path / "top.ivy"
    top.write_text(TOP)
    top = str(top)
    with _queue(timeout=5.0) as (mgr, h):
        first = _compile(mgr, h, top)
        assert mgr.get_cached(top) == _as_stored(first)

        link.unlink()
        link.symlink_to(tmp_path / "b" / "lib.ivy")
        assert mgr.get_cached(top) is None
        again = _compile(mgr, h, top)
    assert again is not first
    assert len(h.procs_for(top)) == 2


def test_an_include_absent_at_the_compile_that_later_appears_is_a_miss(tmp_path):
    source = "#lang ivy1.7\ninclude zz_closure_test_absent\n"
    assert not os.path.exists(
        os.path.join(_STDLIB, "1.7", "zz_closure_test_absent.ivy")
    )
    path = tmp_path / "top.ivy"
    path.write_text(source)
    top = str(path)
    with _queue(timeout=5.0) as (mgr, h):
        first = _compile(mgr, h, top, source)
        assert mgr.get_cached(top) == _as_stored(first)  # an absent name is recorded

        (tmp_path / "zz_closure_test_absent.ivy").write_text(LIB)
        assert mgr.get_cached(top) is None
        again = _compile(mgr, h, top, source)
    assert again is not first
    assert len(h.procs_for(top)) == 2


# -- the standard library of the file's own language version -----------------


def test_the_stdlib_directory_is_ivys_choice_for_the_given_version(monkeypatch):
    from ivy_lsp.core.compilation.compiler_manager import stdlib_dir_for_version

    # Ivy's module global names whatever version was parsed last.
    monkeypatch.setattr(ivy_utils, "ivy_language_version", "1.8")

    assert stdlib_dir_for_version("1.6") == os.path.join(_STDLIB, "1.6")
    assert stdlib_dir_for_version("1.7") == os.path.join(_STDLIB, "1.7")
    assert stdlib_dir_for_version("1.8") == os.path.join(_STDLIB, "1.8")
    assert stdlib_dir_for_version("9.9") is None


def _recursion1_premise() -> None:
    assert os.path.isfile(os.path.join(_STDLIB, "1.7", "recursion1.ivy"))
    assert not os.path.exists(os.path.join(_STDLIB, "1.6", "recursion1.ivy"))


def test_a_version_1_6_file_resolves_stdlib_includes_for_1_6(tmp_path, monkeypatch):
    """Under 1.6, ``recursion1`` resolves nowhere, so the compile can be kept.

    Resolved for 1.7 instead, it names a stdlib file that does not lex, and
    the compile could never be kept.
    """
    _recursion1_premise()
    monkeypatch.setattr(ivy_utils, "ivy_language_version", "1.7")
    source = "#lang ivy1.6\ninclude recursion1\ninclude lib\n"
    top = _workspace(tmp_path, top=source, lib="#lang ivy1.6\ntype l\n")
    with _queue(timeout=5.0) as (mgr, h):
        first = _compile(mgr, h, top, source)
        assert _as_stored(_compile(mgr, h, top, source)) == _as_stored(first)

        (tmp_path / "lib.ivy").write_text("#lang ivy1.6\ntype l\ntype m\n")
        again = _compile(mgr, h, top, source)
    assert again is not first
    assert len(h.procs_for(top)) == 2


def test_a_version_1_7_file_resolves_stdlib_includes_for_1_7(tmp_path, monkeypatch):
    """Under 1.7, ``recursion1`` is the stdlib file that does not lex."""
    _recursion1_premise()
    monkeypatch.setattr(ivy_utils, "ivy_language_version", "1.6")
    source = "#lang ivy1.7\ninclude recursion1\n"
    path = tmp_path / "top.ivy"
    path.write_text(source)
    top = str(path)
    with _queue(timeout=5.0) as (mgr, h):
        first = _compile(mgr, h, top, source)
        again = _compile(mgr, h, top, source)
        assert mgr.get_stats()["cachedFiles"] == 0
    assert again is not first
    assert len(h.procs_for(top)) == 2


# -- a closure file that does not lex ----------------------------------------


def test_a_closure_file_that_does_not_lex_is_never_cached(tmp_path):
    top = _workspace(tmp_path, lib="#lang ivy1.7\ntype l\nfoo'bar\n")
    with _queue(timeout=5.0) as (mgr, h):
        first = _compile(mgr, h, top)
        assert first.success is True  # delivered
        assert mgr.get_stats()["cachedFiles"] == 0
        assert mgr.get_cached(top) is None
        again = _compile(mgr, h, top)
    assert again is not first
    assert len(h.procs_for(top)) == 2


# -- the on-save compile enriches from what it delivered ---------------------


class _RecordingGraph(RequirementGraph):
    """A requirement graph that records the actions it is given."""

    def record_compile_found(self, test_file, order, actions) -> bool:
        for action in actions.values():
            self.actions.setdefault(action.id, action)
        return True

    def get_tests_for_file(self, filepath):
        """Every file is a test of its own here, so a bulk pass filters none."""
        return frozenset({filepath})


def test_the_on_save_compile_enriches_the_graph_from_its_own_result(tmp_path):
    top = _workspace(tmp_path)
    graph = _RecordingGraph()
    compiled = CompiledModuleIR(
        success=True,
        source_file=top,
        actions={"quic.send": ActionIR(name="quic.send")},
    )
    # A manager that stores nothing: the result can only come with delivery.
    with _queue(timeout=5.0, cache_ttl=0.0) as (mgr, h):
        pipeline = AnalysisPipeline(
            model=SemanticModel(),
            parser_adapter=NullParserAdapter(),
            enrichment_adapter=NullAstEnrichmentAdapter(),
            compiler_adapter=CompilerAdapter(mgr),
            compiler_manager=mgr,
            graph_provider=lambda: graph,
        )
        h.plan(top, finish_after=0.0, payload=compiled)
        pipeline.run_tier3_background(TOP, top)
        _join_waiters()

        assert mgr.get_cached(top) is None
    assert set(graph.actions) == {"/quic.send"}


def test_an_on_save_compile_whose_include_changed_records_nothing(tmp_path):
    top = _workspace(tmp_path)
    graph = _RecordingGraph()
    compiled = CompiledModuleIR(
        success=True,
        source_file=top,
        actions={"quic.send": ActionIR(name="quic.send")},
    )
    with _queue(timeout=5.0) as (mgr, h):
        pipeline = AnalysisPipeline(
            model=SemanticModel(),
            parser_adapter=NullParserAdapter(),
            enrichment_adapter=NullAstEnrichmentAdapter(),
            compiler_adapter=CompilerAdapter(mgr),
            compiler_manager=mgr,
            graph_provider=lambda: graph,
        )
        h.plan(top, payload=compiled)
        pipeline.run_tier3_background(TOP, top)
        _wait_started(h, top)
        (tmp_path / "lib.ivy").write_text(LIB_EDITED)
        h.procs_for(top)[0].channel.finish()
        _join_waiters()

    assert pipeline.get_tier3_file_results() == []
    assert graph.actions == {}
    assert pipeline.get_pipeline_state()["tier3Running"] is False


def test_a_save_served_from_the_cache_supersedes_a_running_compile(
    tmp_path, monkeypatch
):
    # Tests (they export), so each save compiles them.
    new_text = "#lang ivy1.7\ninclude lib\nexport action a\n"
    old_text = "#lang ivy1.7\ninclude lib\nexport action b\n"
    top = _workspace(tmp_path, top=new_text)
    graph = _RecordingGraph()

    def compiled(action: str) -> CompiledModuleIR:
        return CompiledModuleIR(
            success=True, source_file=top, actions={action: ActionIR(name=action)}
        )

    # The superseded compile walks its closure again before it delivers, so
    # it delivers after the cache hit; held here, it always does.
    walking, release = threading.Event(), threading.Event()
    old_walks: list = []
    real = cm.include_closure_digest

    def held_old_second_walk(top_text, compile_dir, *, filename="<string>", memo=None):
        if top_text == old_text:
            old_walks.append(filename)
            if len(old_walks) == 2:
                walking.set()
                release.wait(WAIT)
        return real(top_text, compile_dir, filename=filename, memo=memo)

    monkeypatch.setattr(cm, "include_closure_digest", held_old_second_walk)
    with _queue(timeout=5.0, cache_ttl=600.0) as (mgr, h):
        pipeline = AnalysisPipeline(
            model=SemanticModel(),
            parser_adapter=NullParserAdapter(),
            enrichment_adapter=NullAstEnrichmentAdapter(),
            compiler_adapter=CompilerAdapter(mgr),
            compiler_manager=mgr,
            graph_provider=lambda: graph,
        )
        h.plan(top, finish_after=0.0, payload=compiled("new.a"))
        pipeline.analyze(new_text, top, "save")
        _join_waiters()
        h.plan(top, payload=compiled("old.b"))
        pipeline.analyze(old_text, top, "save")
        _wait_started(h, top)

        pipeline.analyze(new_text, top, "save")  # served from the cache
        h.procs_for(top)[1].channel.finish()
        try:
            assert walking.wait(WAIT), "the superseded compile never walked again"
        finally:
            release.set()
        _join_waiters()

    assert len(h.procs_for(top)) == 2
    assert set(graph.actions) == {"/new.a"}
    # The file keeps its newest submission's result: the hit's.
    (row,) = pipeline.get_tier3_file_results()
    assert (row["file"], row["success"], row["marker"]) == (top, True, None)


# -- the TTL still bounds an entry's age -------------------------------------


class _WallClock:
    """The manager module's clock, whose wall time moves only when told.

    Its monotonic time stays real: the queue's budgets read it.
    """

    def __init__(self) -> None:
        self.now = time.time()

    def time(self) -> float:
        return self.now

    @staticmethod
    def monotonic() -> float:
        return time.monotonic()


def test_an_entry_older_than_the_ttl_is_not_served(tmp_path, monkeypatch):
    clock = _WallClock()
    monkeypatch.setattr(cm, "time", clock)
    top = _workspace(tmp_path)
    with _queue(timeout=5.0, cache_ttl=600.0) as (mgr, h):
        first = _compile(mgr, h, top)
        clock.now += 599.0
        assert mgr.get_cached(top) == _as_stored(first)
        assert mgr.cached_count([top]) == 1

        clock.now += 2.0
        assert mgr.cached_count([top]) == 0
        assert mgr.get_cached(top) is None
        again = _compile(mgr, h, top)
    assert again is not first
    assert len(h.procs_for(top)) == 2


# -- the walks around a compile ----------------------------------------------


def test_the_second_walk_holds_no_compile_slot(tmp_path, monkeypatch):
    top = _workspace(tmp_path)
    other_source = "#lang ivy1.7\ntype o\n"
    other_path = tmp_path / "other.ivy"
    other_path.write_text(other_source)
    other = str(other_path)
    walking, release = threading.Event(), threading.Event()
    walks: Counter = Counter()
    real = cm.include_closure_digest

    def held_second_walk(top_text, compile_dir, *, filename="<string>", memo=None):
        walks[filename] += 1
        if filename == top and walks[filename] == 2:
            walking.set()
            release.wait(WAIT)
        return real(top_text, compile_dir, filename=filename, memo=memo)

    monkeypatch.setattr(cm, "include_closure_digest", held_second_walk)
    got = _Collector()
    with _queue(timeout=5.0, max_concurrent=1, queue_timeout=5.0) as (mgr, h):
        try:
            h.plan(top, finish_after=0.0)
            mgr.compile_async(TOP, top, got.callback("top"))
            assert walking.wait(WAIT), "the second walk never started"

            # One slot, and the first compile's waiter is still walking:
            # another file's compile starts and is delivered meanwhile.
            h.plan(other, finish_after=0.0)
            mgr.compile_async(other_source, other, got.callback("other"))
            _wait_started(h, other)
            assert got.one("other").success is True
            assert got.of("top") == []
        finally:
            release.set()
        first = got.one("top")
        assert first.success is True
        assert mgr.get_cached(top) == _as_stored(first)  # its closure held: stored


def test_a_first_walk_that_raises_still_compiles_uncached(
    tmp_path, monkeypatch, caplog
):
    caplog.set_level(logging.WARNING, logger=cm.logger.name)

    def broken_walk(*args, **kwargs):
        raise RuntimeError("walk broke")

    monkeypatch.setattr(cm, "include_closure_digest", broken_walk)
    top = _workspace(tmp_path)
    with _queue(timeout=5.0) as (mgr, h):
        first = _compile(mgr, h, top)
        again = _compile(mgr, h, top)
        assert mgr.get_stats()["cachedFiles"] == 0
    assert first.success is True
    # Neither walk made a digest: nothing to compare, so nothing changed.
    assert first.closure_changed is False
    assert again is not first
    assert len(h.procs_for(top)) == 2
    assert any(
        r.levelno == logging.WARNING
        and r.getMessage().startswith(
            f"Could not walk the include closure of {top}; it compiles uncached"
        )
        for r in caplog.records
    )


# -- whether the closure changed while the compile ran -----------------------


@pytest.mark.parametrize("ttl", [600.0, 0.0], ids=["caching", "zero-ttl"])
def test_an_include_edited_while_its_compile_runs_is_delivered_as_changed(
    tmp_path, ttl
):
    top = _workspace(tmp_path)
    got = _Collector()
    with _queue(timeout=5.0, cache_ttl=ttl) as (mgr, h):
        mgr.compile_async(TOP, top, got.callback("first"))
        _wait_started(h, top)
        (tmp_path / "lib.ivy").write_text(LIB_EDITED)
        h.procs_for(top)[0].channel.finish()
        first = got.one("first")
    assert (first.success, first.closure_changed) == (True, True)


def test_an_include_that_stops_lexing_while_its_compile_runs_is_changed(tmp_path):
    top = _workspace(tmp_path)
    got = _Collector()
    with _queue(timeout=5.0) as (mgr, h):
        mgr.compile_async(TOP, top, got.callback("first"))
        _wait_started(h, top)
        (tmp_path / "lib.ivy").write_text("#lang ivy1.7\ntype l\nfoo'bar\n")
        h.procs_for(top)[0].channel.finish()
        first = got.one("first")
    assert first.closure_changed is True


def test_a_second_walk_that_raises_after_a_first_digest_is_changed(
    tmp_path, monkeypatch
):
    walks: Counter = Counter()
    real = cm.include_closure_digest

    def second_walk_raises(top_text, compile_dir, *, filename="<string>", memo=None):
        walks[filename] += 1
        if walks[filename] == 2:
            raise RuntimeError("walk broke")
        return real(top_text, compile_dir, filename=filename, memo=memo)

    monkeypatch.setattr(cm, "include_closure_digest", second_walk_raises)
    top = _workspace(tmp_path)
    with _queue(timeout=5.0) as (mgr, h):
        first = _compile(mgr, h, top)
    assert walks[top] == 2
    assert (first.success, first.closure_changed) == (True, True)


@pytest.mark.parametrize("second", ["digest", "none"])
def test_a_first_walk_that_made_no_digest_is_never_changed(
    tmp_path, monkeypatch, second
):
    walks: Counter = Counter()
    real = cm.include_closure_digest

    def first_walk_makes_none(top_text, compile_dir, *, filename="<string>", memo=None):
        walks[filename] += 1
        if walks[filename] == 1 or second == "none":
            return None
        return real(top_text, compile_dir, filename=filename, memo=memo)

    monkeypatch.setattr(cm, "include_closure_digest", first_walk_makes_none)
    top = _workspace(tmp_path)
    with _queue(timeout=5.0) as (mgr, h):
        first = _compile(mgr, h, top)
    assert walks[top] == 2
    assert first.closure_changed is False


def test_an_unchanged_closure_and_a_cache_hit_are_delivered_unchanged(tmp_path):
    top = _workspace(tmp_path)
    got = _Collector()
    with _queue(timeout=5.0, cache_ttl=600.0) as (mgr, h):
        first = _compile(mgr, h, top)
        mgr.compile_async(TOP, top, got.callback("hit"))
        ((_, hit, thread),) = got.of("hit")
    assert first.closure_changed is False
    # Served from the cache, on the calling thread.
    assert _as_stored(hit) == _as_stored(first)
    assert thread == threading.current_thread().name
    assert len(h.procs_for(top)) == 1


# -- a cache hit supersedes a running compile of the same file ---------------

OLD = "#lang ivy1.7\ninclude lib\ntype old\n"


def test_a_cache_hit_supersedes_a_running_compile_of_the_same_file(tmp_path):
    top = _workspace(tmp_path)
    got = _Collector()
    with _queue(timeout=5.0, cache_ttl=600.0) as (mgr, h):
        new = _compile(mgr, h, top)
        mgr.compile_async(OLD, top, got.callback("old"))
        _wait_started(h, top)
        mgr.compile_async(TOP, top, got.callback("hit"))
        # Killed before the hit returns, so a regression fails here, not on a wait.
        assert h.procs_for(top)[1].channel.killed is True
        ((_, hit, thread),) = got.of("hit")
        old = got.one("old")
        _join_waiters()
        # The withdrawn compile stored nothing.
        assert mgr.get_cached(top) == _as_stored(new)
    assert _as_stored(hit) == _as_stored(new)
    assert thread == threading.current_thread().name
    assert (old.success, old.marker) == (False, "superseded")
    assert len(h.procs_for(top)) == 2


# -- a many-file check shares what it reads within one call ------------------


def test_cached_count_reads_each_closure_file_once_per_call(tmp_path, monkeypatch):
    (tmp_path / "deep.ivy").write_text("#lang ivy1.7\ntype d\n")
    (tmp_path / "shared.ivy").write_text("#lang ivy1.7\ninclude deep\n")
    sources = {
        "t1.ivy": "#lang ivy1.7\ninclude shared\n",
        "t2.ivy": "#lang ivy1.7\ninclude shared\ninclude deep\n",
    }
    tops = {}
    for name, text in sources.items():
        (tmp_path / name).write_text(text)
        tops[name] = str(tmp_path / name)
    shared = os.path.realpath(tmp_path / "shared.ivy")
    deep = os.path.realpath(tmp_path / "deep.ivy")

    with _queue(timeout=5.0) as (mgr, h):
        for name, text in sources.items():
            _compile(mgr, h, tops[name], text)

        lexed: list = []
        real = token_stream.tokenize_ivy

        def spy(source, filename="<string>"):
            lexed.append(filename)
            return real(source, filename)

        monkeypatch.setattr(token_stream, "tokenize_ivy", spy)
        t1, t2 = tops["t1.ivy"], tops["t2.ivy"]

        assert mgr.cached_count([t1, t2, t1]) == 3  # a path given twice counts
        once = Counter(lexed)
        assert (once[shared], once[deep], once[t1], once[t2]) == (1, 1, 1, 1)

        lexed.clear()
        assert mgr.cached_count([t1, t2]) == 2
        again = Counter(lexed)  # nothing was kept from the call before
        assert (again[shared], again[deep]) == (1, 1)

        (tmp_path / "deep.ivy").write_text("#lang ivy1.7\ntype d\ntype e\n")
        assert mgr.cached_count([t1, t2]) == 0
