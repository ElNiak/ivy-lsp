"""A reader never sees the requirement graph's cleared state while it is rebuilt.

Three steps rebuild part of the graph: the deep index's replace of a test entry
file's rows, the re-wire of the READS, DEPENDS_ON and PROPAGATED_FROM edges,
and the scope recompute's refill of the mirror registry. A reader on another
thread must meet either the state before the step or the state after it.

Each race stops the writer at a hook and lets one reader look. The writer's hook
sets ``cleared`` and waits up to ``WINDOW`` for the reader; the reader reads,
then sets ``proceed``. A reader that finishes inside the window saw the state
the writer had at the hook. A reader the graph's lock holds back reads once the
writer's hold ends, and the hook's wait times out: each race says which of the
two it expects, so a hook the writer never reaches cannot pass.

Every reader outside the graph's classes reads one copy of the graph per call
(``snapshot()``), and the graph's own readers take its lock, so they too meet
either state. One race per reader stops the deep index's replace of a test entry
file's rows after the old rows went, inside the writer's hold: the reader must
see the file's rows. A reader whose first call into the graph already takes its
lock would wait out a hold that began before it, so its replace starts right
after that first call returns instead. The gaps mode's fallback reads a table no
writer changes in several steps under one hold, so its test changes that table
under the fallback's own loop.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
from types import SimpleNamespace
from typing import Any, Callable, Coroutine, List, Optional, Set, Tuple

import pytest

from ivy_lsp.core.analysis.light_mode_extractor import extract_requirements_light
from ivy_lsp.core.analysis.requirement_graph import (
    EdgeType,
    PropertyNode,
    RequirementGraph,
)
from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel
from ivy_lsp.core.coverage_hints import compute_coverage_hints
from ivy_lsp.core.indexer import scope_manager
from ivy_lsp.core.indexer.include_resolver import IncludeResolver
from ivy_lsp.core.indexer.parallel_indexer import ParallelDeepIndexer, WorkerResult
from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer
from ivy_lsp.core.parsing.fallback_parser import FallbackOnlyParser
from ivy_lsp.core.semantic.nodes import RfcRequirement
from ivy_lsp.infra.config import reset_config
from ivy_lsp.lsp.completion import compute_semantic_completions
from ivy_lsp.lsp.diagnostics.compute import compute_requirement_diagnostics
from ivy_lsp.lsp.ui.code_lens import compute_code_lenses
from ivy_lsp.mcp.tools.search import build_corpus

pytestmark = pytest.mark.unit

WAIT = 10.0
WINDOW = 0.5
DEEP_INDEX_THREAD = "ivy-deep-index"
WIRING = frozenset({EdgeType.READS, EdgeType.DEPENDS_ON, EdgeType.PROPAGATED_FROM})
UNUSED_STATE_VAR = "ivy.state.unusedStateVar"
DEAD_GUARD = "ivy.require.deadGuard"
INHERITED_REQUIREMENTS = "ivy.module.inheritedRequirements"
COVERAGE_TOOL_MODULE = "ivy_lsp.mcp.tools.traceability"

# A test entry point with one requirement row, valid for Ivy's own parser.
_ENTRY_TEXT = """#lang ivy1.7

relation ready

action go = {
    ready := true
}

before go {
    require ~ready;
}

export go
"""

# A module whose requirement reads two state variables. ``ready`` is read and
# never written, so only its READS edge keeps the unused-state-variable hint
# away; it is an individual, so its node carries its file and the hint visits it.
_MODULE_TEXT = """#lang ivy1.7

type cid
relation seen(C:cid)
individual ready : bool

action recv(c:cid) = {
    seen(c) := true
}

after recv {
    require ready & seen(c);
}
"""
_INCLUDING_TEST_TEXT = "#lang ivy1.7\n\ninclude p_mod\nexport recv\n"
_SPARE_TEXT = "#lang ivy1.7\n\naction spare_step\n"

# A test entry point with two requirement rows, valid for Ivy's own parser: one
# monitors an imported action (the scoped counts read it), and one is a dead
# guard on an exported action (the coverage hints report it).
_TWO_MONITORS_TEXT = """#lang ivy1.7

relation ready

action go = {
    ready := true
}

action recv

before recv {
    require ~ready;
}

before go {
    require false;
}

export go
import recv
"""
# A document beside the second entry point that includes it, so the include
# lens and the inherited-requirements diagnostic count that entry point's rows.
_OPENER_TEXT = "#lang ivy1.7\n\ninclude t1_test\n"
# One requirement manifest, so ivy_coverage's matrix reaches its reply.
_MANIFEST_TEXT = (
    "rfc: RFCTEST\n"
    "requirements:\n"
    "  testproto:1.1:\n"
    "    text: Sender MUST do the thing.\n"
    "    section: '1.1'\n"
    "    level: MUST\n"
    "    layer: transport\n"
    "    testable: true\n"
)


class _Race:
    """One writer stopped at a hook, one reader looking at that moment."""

    def __init__(self, read: Callable[[Any], object]) -> None:
        self.cleared = threading.Event()
        self.proceed = threading.Event()
        self.fired = 0
        self.window: List[bool] = []
        self._subject: Any = None
        self._observed: List[object] = []
        self._read = read
        self._reader = threading.Thread(
            target=self._run, daemon=True, name="graph-reader"
        )
        self._reader.start()

    def _run(self) -> None:
        if self.cleared.wait(WAIT):
            self._observed.append(self._read(self._subject))
        self.proceed.set()

    def stop_here(self, subject: Any = None) -> None:
        """Let the reader look at what the writer holds now, once."""
        self.fired += 1
        if self.fired > 1:
            return
        self._subject = subject
        self.cleared.set()
        self.window.append(self.proceed.wait(WINDOW))

    def seen(self) -> object:
        """Return what the reader saw, once the writer reached the hook."""
        self._reader.join(WAIT)
        assert not self._reader.is_alive(), "the reader never finished"
        assert self.fired >= 1, "the writer never reached the hook"
        assert len(self._observed) == 1
        return self._observed[0]


def _hook(
    monkeypatch: pytest.MonkeyPatch,
    owner: Any,
    name: str,
    race: _Race,
    when: Optional[Callable[..., bool]] = None,
    subject: Optional[Callable[..., Any]] = None,
) -> None:
    """Stop the writer at the entry of *owner*'s *name* when *when* holds."""
    original = getattr(owner, name)

    def hooked(*args: Any, **kwargs: Any) -> Any:
        if when is None or when(*args, **kwargs):
            race.stop_here(subject(*args, **kwargs) if subject else None)
        return original(*args, **kwargs)

    monkeypatch.setattr(owner, name, hooked)


def _on_the_deep_index(*_args: Any, **_kwargs: Any) -> bool:
    return threading.current_thread().name == DEEP_INDEX_THREAD


def _write(root: str, rel: str, text: str) -> str:
    path = os.path.join(root, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    return path


@pytest.fixture
def parse_workers(monkeypatch):
    """Set the deep index's worker count for one test."""

    def _set(count: int) -> None:
        monkeypatch.setenv("IVY_LSP_PARSE_WORKERS", str(count))
        reset_config()

    yield _set
    monkeypatch.delenv("IVY_LSP_PARSE_WORKERS", raising=False)
    reset_config()


class _DeepIndexed:
    """Test entry points whose every index runs a deep index; waits for each."""

    def __init__(self, root, parser, count: int, text: str = _ENTRY_TEXT) -> None:
        self.root = os.path.realpath(root)
        self.tests = [
            _write(self.root, f"p_tests/t{i}_test.ivy", text) for i in range(count)
        ]
        self.done = threading.Event()
        self.indexer = WorkspaceIndexer(
            self.root, parser, IncludeResolver(self.root), done_callback=self.done.set
        )
        self.index(self.indexer.index_workspace)

    def index(self, start: Callable[[], object]) -> None:
        self.done.clear()
        start()
        assert self.done.wait(WAIT * 3), "the deep index never ended"

    def rows(self, filepath: str) -> int:
        """Count *filepath*'s requirement rows, read under the graph's lock."""
        snap = self.indexer.requirement_graph.snapshot()
        return sum(1 for r in snap.requirements.values() if r.file == filepath)


class _SucceedingParser:
    """A parser whose every parse succeeds with no tree, so the deep index runs."""

    def parse(self, source: str, filepath: str) -> SimpleNamespace:
        return SimpleNamespace(success=True, ast=None, errors=[])


def _light_rows(filepaths):
    """A stub worker pool's parse: each file's lexer-read rows, as plain dicts."""
    results = {}
    for f in filepaths:
        with open(f) as fh:
            reqs, writes = extract_requirements_light(fh.read(), f)
        results[f] = WorkerResult(
            filepath=f,
            success=True,
            symbols=[],
            requirements=[r.to_dict() for r in reqs],
            writes=writes,
        )
    return results


class _Pause:
    """A writer stopped at a hook until the reader is done, for at most ``WINDOW``.

    For a writer the reader's own call starts (:func:`_after_the_first_call`):
    the reader looks while the writer is stopped, then releases it.
    """

    def __init__(self) -> None:
        self.reached = threading.Event()
        self.fired = 0
        self._released = threading.Event()

    def stop_here(self, subject: Any = None) -> None:
        """Stop the writer here, the first time only."""
        self.fired += 1
        if self.fired > 1:
            return
        self.reached.set()
        self._released.wait(WINDOW)

    def release(self) -> None:
        """Let the writer go on."""
        self._released.set()


def _after_the_first_call(
    monkeypatch: pytest.MonkeyPatch,
    graph: Any,
    names: Tuple[str, ...],
    writer: threading.Thread,
    pause: _Pause,
) -> None:
    """Start *writer* right after the reader's first call to one of *names* returns.

    The reader goes on only once the writer is stopped at *pause*, so what the
    reader reads after that call meets the writer's hold.
    """

    def wrap(original: Callable[..., Any]) -> Callable[..., Any]:
        def first_call_starts_the_writer(*args: Any, **kwargs: Any) -> Any:
            result = original(*args, **kwargs)
            if writer.ident is None:
                writer.start()
                assert pause.reached.wait(WAIT), "the writer never reached its hook"
            return result

        return first_call_starts_the_writer

    for name in names:
        monkeypatch.setattr(graph, name, wrap(getattr(graph, name)))


def _two_monitor_entries(tmp_path, parse_workers, count: int = 2) -> "_DeepIndexed":
    """*count* entry points of ``_TWO_MONITORS_TEXT``, deep-indexed serially by Ivy."""
    pytest.importorskip("ivy")
    from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

    parse_workers(1)
    return _DeepIndexed(tmp_path, IvyParserWrapper(), count, _TWO_MONITORS_TEXT)


def _stop_the_replace_of(
    monkeypatch: pytest.MonkeyPatch,
    entry: str,
    race: Any,
    writer: str = DEEP_INDEX_THREAD,
) -> None:
    """Stop the replace of *entry*'s rows in its hold, the old rows gone.

    The replace is the one the thread named *writer* makes: the deep index's by
    default. A full index puts a new graph in place first, so a reader racing the
    deep index fetches the graph when it reads, never before.
    """

    def the_entrys_row_on_the_writer(
        _graph: Any, node: Any, *_args: Any, **_kwargs: Any
    ) -> bool:
        return threading.current_thread().name == writer and node.file == entry

    _hook(
        monkeypatch,
        ScopedRequirementModel,
        "add_requirement",
        race,
        when=the_entrys_row_on_the_writer,
    )


def _text_of(result: Any) -> str:
    """The text of an MCP tool call's result, in any of the shapes it comes in."""
    if isinstance(result, dict):
        return result["result"] if "result" in result else json.dumps(result)
    if isinstance(result, tuple):
        if len(result) > 1 and isinstance(result[1], dict) and "result" in result[1]:
            return result[1]["result"]
        result = result[0]
    return "\n".join(
        block.text if hasattr(block, "text") else block["text"] for block in result
    )


class _OneLoop:
    """One event loop on a thread of its own, shared by callers on any thread."""

    def __init__(self) -> None:
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._loop.run_forever, daemon=True, name="tool-loop"
        )
        self._thread.start()

    def run(self, call: Coroutine[Any, Any, Any]) -> Any:
        """Run *call* on the loop and wait for its result."""
        return asyncio.run_coroutine_threadsafe(call, self._loop).result(WAIT * 3)

    def close(self) -> None:
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(WAIT)
        self._loop.close()


def _rfc(rid: str) -> RfcRequirement:
    return RfcRequirement(
        id=rid,
        rfc="RFCPROBE",
        section=rid.split(":")[1],
        text=f"text of {rid}",
        level="MUST",
    )


class _HashedOnceByTheCoverageTool(str):
    """An RFC id whose hash adds an RFC requirement to *graph*, once.

    It fires the first time code of the coverage tool's own module takes the
    hash once armed, so the write lands inside that code's loop over the table.
    """

    def __new__(cls, value: str, graph: Any) -> "_HashedOnceByTheCoverageTool":
        made = super().__new__(cls, value)
        made.graph = graph
        made.armed = False
        made.fired = 0
        return made

    def __hash__(self) -> int:
        caller = sys._getframe(1).f_globals.get("__name__")
        if self.armed and caller == COVERAGE_TOOL_MODULE:
            self.armed = False
            self.fired += 1
            self.graph.add_rfc_requirement(_rfc("probe:9.9"))
        return str.__hash__(self)


class TestTheDeepIndexReplacesAFilesRowsInOneHold:
    def test_the_serial_replace(self, tmp_path, parse_workers, monkeypatch):
        pytest.importorskip("ivy")
        from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

        parse_workers(1)
        ws = _DeepIndexed(tmp_path, IvyParserWrapper(), 1)
        assert ws.rows(ws.tests[0]) == 1
        race = _Race(ws.rows)
        _hook(
            monkeypatch,
            ScopedRequirementModel,
            "add_file_requirements",
            race,
            when=_on_the_deep_index,
            subject=lambda _graph, filepath, *_a, **_k: filepath,
        )

        ws.index(ws.indexer.reindex)

        assert race.seen() == 1
        assert race.window == [True]
        assert ws.rows(ws.tests[0]) == 1

    def test_a_failed_serial_extraction_leaves_the_file_no_rows(
        self, tmp_path, parse_workers, monkeypatch
    ):
        pytest.importorskip("ivy")
        from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

        parse_workers(1)
        ws = _DeepIndexed(tmp_path, IvyParserWrapper(), 1)
        assert ws.rows(ws.tests[0]) == 1
        failed: List[str] = []
        extract = scope_manager.extract_requirements

        def failing(source, filepath, **kwargs):
            if _on_the_deep_index():
                failed.append(filepath)
                raise ValueError("extraction failed")
            return extract(source, filepath, **kwargs)

        monkeypatch.setattr(scope_manager, "extract_requirements", failing)

        ws.index(ws.indexer.reindex)

        assert failed == [ws.tests[0]]
        assert ws.rows(ws.tests[0]) == 0

    def test_the_parallel_replace(self, tmp_path, parse_workers, monkeypatch):
        parse_workers(2)
        monkeypatch.setattr(
            ParallelDeepIndexer, "parse_files", lambda _self, fs: _light_rows(fs)
        )
        ws = _DeepIndexed(tmp_path, _SucceedingParser(), 4)
        assert all(ws.rows(t) == 1 for t in ws.tests)
        race = _Race(ws.rows)
        _hook(
            monkeypatch,
            ScopedRequirementModel,
            "add_file_requirements",
            race,
            when=_on_the_deep_index,
            subject=lambda _graph, filepath, *_a, **_k: filepath,
        )

        ws.index(ws.indexer.reindex)

        assert race.seen() == 1
        assert race.window == [True]
        assert all(ws.rows(t) == 1 for t in ws.tests)

    def test_a_worker_row_that_cannot_be_read_leaves_the_file_no_rows(
        self, tmp_path, parse_workers, monkeypatch
    ):
        parse_workers(2)

        def unreadable(_self, filepaths):
            results = _light_rows(filepaths)
            for result in results.values():
                result.requirements = [{"id": "not a requirement row"}]
            return results

        monkeypatch.setattr(
            ParallelDeepIndexer, "parse_files", lambda _self, fs: _light_rows(fs)
        )
        ws = _DeepIndexed(tmp_path, _SucceedingParser(), 4)
        assert all(ws.rows(t) == 1 for t in ws.tests)
        monkeypatch.setattr(ParallelDeepIndexer, "parse_files", unreadable)

        ws.index(ws.indexer.reindex)

        assert [ws.rows(t) for t in ws.tests] == [0, 0, 0, 0]


class _Wired:
    """A module, a test including it and two properties, lexer-read and wired.

    The re-wire and the scope recompute run through ``forget_files`` on a spare
    file, one of their callers.
    """

    def __init__(self, root) -> None:
        self.root = os.path.realpath(root)
        self.module = _write(self.root, "p_stack/p_mod.ivy", _MODULE_TEXT)
        self.test = _write(self.root, "p_tests/p_server_test.ivy", _INCLUDING_TEST_TEXT)
        self._spares = [
            _write(self.root, f"p_stack/spare{i}.ivy", _SPARE_TEXT) for i in range(3)
        ]
        self.indexer = WorkspaceIndexer(
            self.root, FallbackOnlyParser(), IncludeResolver(self.root)
        )
        self.indexer.index_workspace()
        # This resolver does not resolve the include by name; add the edge it
        # would give, so the module's requirement propagates to the test.
        self.indexer.include_graph.add_edge(self.test, self.module)
        for line, kind in ((20, "axiom"), (21, "invariant")):
            self.graph.add_property(
                PropertyNode(
                    id=f"{self.module}:{line}",
                    kind=kind,
                    name=f"{kind}_seen",
                    formula_text="seen(X) | ~seen(X)",
                    file=self.module,
                    line=line,
                )
            )
        self.rebuild()
        assert WIRING <= self.edge_types()
        assert self.mirrors() == [self.test]

    @property
    def graph(self) -> ScopedRequirementModel:
        return self.indexer.requirement_graph

    def rebuild(self) -> None:
        """Re-wire the graph and recompute the scopes, as forgetting a file does."""
        self.indexer.forget_files([self._spares.pop()])

    def edge_types(self, _subject: Any = None) -> Set[EdgeType]:
        """The graph's edge types, read under its lock."""
        return {etype for _s, etype, _d in self.graph.snapshot().edges}

    def mirrors(self, _subject: Any = None) -> List[str]:
        return sorted(m.entry_file for m in self.indexer.mirror_registry.all_mirrors())

    def unused_hints(self) -> List[str]:
        return [
            h.message
            for h in compute_coverage_hints(self.graph, self.module)
            if h.code == UNUSED_STATE_VAR
        ]


class TestTheReWireIsOneHold:
    @pytest.mark.parametrize("step", ["wire_state_var_edges", "wire_dependency_edges"])
    def test_a_reader_meets_every_wiring_edge(self, tmp_path, monkeypatch, step):
        ws = _Wired(tmp_path)
        race = _Race(ws.edge_types)
        _hook(monkeypatch, ws.graph, step, race)

        ws.rebuild()

        seen = race.seen()
        assert isinstance(seen, set) and WIRING <= seen
        assert race.window == [False]

    def test_nothing_is_cleared_before_the_hold(self, tmp_path, monkeypatch):
        ws = _Wired(tmp_path)
        race = _Race(ws.edge_types)
        _hook(monkeypatch, ws.graph, "rewire", race)

        ws.rebuild()

        seen = race.seen()
        assert isinstance(seen, set) and WIRING <= seen
        assert race.window == [True]
        assert WIRING <= ws.edge_types()

    def test_a_read_only_state_variable_is_never_reported_unused(
        self, tmp_path, monkeypatch
    ):
        """The hint never meets a re-wire half done.

        ``ready`` is only read, so only its READS edge keeps the hint away. A
        re-wire starts right after the hint's first call into the graph returns
        and stops after its clear, inside its hold, until the hint is done: the
        hint reads one copy of the graph taken before, never the cleared edges.
        """
        ws = _Wired(tmp_path)
        assert ws.unused_hints() == []
        ready = ws.graph.node_id_for(ws.module, "ready")
        assert ready in ws.graph.snapshot().state_vars
        pause = _Pause()
        wire = ws.graph.wire_state_var_edges

        def wire_after_a_pause(*args: Any, **kwargs: Any) -> Any:
            pause.stop_here()
            return wire(*args, **kwargs)

        monkeypatch.setattr(ws.graph, "wire_state_var_edges", wire_after_a_pause)
        writer = threading.Thread(target=ws.rebuild, daemon=True, name="re-wire")
        _after_the_first_call(
            monkeypatch, ws.graph, ("compile_found_ids", "snapshot"), writer, pause
        )

        hints = ws.unused_hints()
        pause.release()
        writer.join(WAIT)

        assert not writer.is_alive(), "the re-wire never finished"
        assert pause.reached.is_set()
        assert hints == []


class TestTheMirrorsAreSwappedInOneHold:
    @pytest.mark.parametrize(
        "step, reader_waits",
        [
            ("the scope loop", False),
            ("the registry's refill", True),
        ],
    )
    def test_a_reader_meets_the_mirrors(
        self, tmp_path, monkeypatch, step, reader_waits
    ):
        ws = _Wired(tmp_path)
        race = _Race(ws.mirrors)
        if step == "the scope loop":
            # The loop's per-file call; the graph is written only at the swap.
            _hook(monkeypatch, scope_manager, "scope_kind", race)
        else:
            _hook(monkeypatch, ws.indexer.mirror_registry, "register", race)

        ws.rebuild()

        assert race.seen() == [ws.test]
        assert race.window == [not reader_waits]
        assert ws.mirrors() == [ws.test]

    def test_a_scope_that_is_gone_takes_its_mirror_with_it(self, tmp_path):
        ws = _Wired(tmp_path)

        ws.indexer.forget_files([ws.test])

        assert ws.mirrors() == []


class TestAReaderOutsideTheGraphMeetsAReplaceWhole:
    """Each reader sees an entry point's rows while the deep index replaces them."""

    def test_the_coverage_hints_see_its_dead_guard(
        self, tmp_path, parse_workers, monkeypatch
    ):
        """The hints' first call takes the lock, so the replace starts after it.

        Begun earlier, the replace's hold would hold that first call back until
        it ended. The replace is the entry point's own re-index, as a save of it
        starts, which writes the graph in place.
        """
        ws = _two_monitor_entries(tmp_path, parse_workers)
        entry = ws.tests[1]
        graph = ws.indexer.requirement_graph

        def dead_guards() -> List[int]:
            hints = compute_coverage_hints(graph, entry)
            return [h.line for h in hints if h.code == DEAD_GUARD]

        before = dead_guards()
        assert len(before) == 1
        pause = _Pause()
        _stop_the_replace_of(monkeypatch, entry, pause, writer="re-index")
        writer = threading.Thread(
            target=ws.indexer.reindex_own_file,
            args=(entry, ws.indexer.next_reindex_generation(entry)),
            daemon=True,
            name="re-index",
        )
        _after_the_first_call(
            monkeypatch, graph, ("compile_found_ids", "snapshot"), writer, pause
        )

        seen = dead_guards()
        pause.release()
        writer.join(WAIT * 3)

        assert not writer.is_alive(), "the re-index never finished"
        assert pause.reached.is_set()
        assert ws.indexer.requirement_graph is graph
        assert seen == before
        assert ws.rows(entry) == 2

    def test_completion_finds_the_monitor_the_cursor_is_in(
        self, tmp_path, parse_workers, monkeypatch
    ):
        ws = _two_monitor_entries(tmp_path, parse_workers)
        entry = ws.tests[1]
        rows = ws.indexer.requirement_graph.snapshot().requirements.values()
        line = min(r.line for r in rows if r.file == entry)

        def offered(_subject: Any = None) -> List[str]:
            graph = ws.indexer.requirement_graph
            items = compute_semantic_completions(graph, entry, line, "before")
            return [item["label"] for item in items]

        assert offered()
        race = _Race(offered)
        _stop_the_replace_of(monkeypatch, entry, race)

        ws.index(ws.indexer.reindex)

        assert race.seen()
        assert race.window == [False]

    def test_the_include_lens_counts_its_rows(
        self, tmp_path, parse_workers, monkeypatch
    ):
        ws = _two_monitor_entries(tmp_path, parse_workers)
        opener = os.path.join(ws.root, "p_tests", "opener.ivy")

        def titles(_subject: Any = None) -> List[str]:
            lenses = compute_code_lenses(ws.indexer, opener, _OPENER_TEXT)
            return [lens.command.title for lens in lenses]

        before = titles()
        assert before == ["brings 2 requirements into scope"]
        race = _Race(titles)
        _stop_the_replace_of(monkeypatch, ws.tests[1], race)

        ws.index(ws.indexer.reindex)

        assert race.seen() == before
        assert race.window == [False]

    def test_the_inherited_requirements_diagnostic_counts_its_rows(
        self, tmp_path, parse_workers, monkeypatch
    ):
        ws = _two_monitor_entries(tmp_path, parse_workers)
        opener = os.path.join(ws.root, "p_tests", "opener.ivy")

        def inherited(_subject: Any = None) -> List[str]:
            diags = compute_requirement_diagnostics(_OPENER_TEXT, opener, ws.indexer)
            return [d.message for d in diags if d.code == INHERITED_REQUIREMENTS]

        before = inherited()
        assert len(before) == 1 and before[0].startswith("Brings 2 requirements")
        race = _Race(inherited)
        _stop_the_replace_of(monkeypatch, ws.tests[1], race)

        ws.index(ws.indexer.reindex)

        assert race.seen() == before
        assert race.window == [False]

    def test_the_search_corpus_holds_its_rows(
        self, tmp_path, parse_workers, monkeypatch
    ):
        ws = _two_monitor_entries(tmp_path, parse_workers)
        entry = ws.tests[1]
        rel = os.path.relpath(entry, ws.root)

        def records(_subject: Any = None) -> List[str]:
            corpus = build_corpus(ws.indexer.requirement_graph, ws.root)
            return sorted(r["id"] for r in corpus if r["file"] == rel)

        before = records()
        assert len(before) == 2
        race = _Race(records)
        _stop_the_replace_of(monkeypatch, entry, race)

        ws.index(ws.indexer.reindex)

        assert race.seen() == before
        assert race.window == [False]

    def test_coverage_names_the_extraction_tier_of_its_rows(
        self, tmp_path, parse_workers, monkeypatch
    ):
        """With one entry point, its rows are the only ones that name a tier.

        The tool is given one graph object, so the replace is the entry point's
        own re-index, as a save of it starts, which writes that graph in place.
        """
        from ivy_lsp.mcp.startup import start_mcp

        _write(str(tmp_path), "testproto_requirements.yaml", _MANIFEST_TEXT)
        ws = _two_monitor_entries(tmp_path, parse_workers, count=1)
        entry = ws.tests[0]
        graph = ws.indexer.requirement_graph
        tool_loop = _OneLoop()
        try:
            mcp = start_mcp(
                workspace_root=ws.root, requirement_graph=graph, _return_app=True
            )

            def tiers(_subject: Any = None) -> Any:
                call = mcp.call_tool("ivy_coverage", {"mode": "matrix"})
                return json.loads(_text_of(tool_loop.run(call)))["extraction_tiers"]

            assert tiers() == ["ast"]
            race = _Race(tiers)
            _stop_the_replace_of(monkeypatch, entry, race, writer="MainThread")

            ws.indexer.reindex_own_file(
                entry, ws.indexer.next_reindex_generation(entry)
            )

            assert ws.indexer.requirement_graph is graph
            assert race.seen() == ["ast"]
            assert race.window == [False]
        finally:
            tool_loop.close()

    def test_the_scoped_counts_see_its_imported_actions_monitor(
        self, tmp_path, parse_workers, monkeypatch
    ):
        ws = _two_monitor_entries(tmp_path, parse_workers)
        entry = ws.tests[1]

        def counts(_subject: Any = None) -> Any:
            return ws.indexer.requirement_graph.get_scoped_nct_counts(entry, "recv")

        before = counts()
        assert before == [{"kind": "require", "count": 1, "nct_tag": "ASSUMPTION"}]
        race = _Race(counts)
        _stop_the_replace_of(monkeypatch, entry, race)

        ws.index(ws.indexer.reindex)

        assert race.seen() == before
        assert race.window == [False]


class TestTheGapsFallbackReadsOneCopy:
    @pytest.mark.asyncio
    async def test_an_rfc_requirement_added_under_its_loop_is_not_met(self, tmp_path):
        """No writer changes this table in several steps, so it changes mid-loop."""
        from ivy_lsp.mcp.startup import start_mcp

        graph = RequirementGraph()
        armed = _HashedOnceByTheCoverageTool("probe:2.2", graph)
        for rid in ("probe:1.1", armed, "probe:3.3"):
            graph.add_rfc_requirement(_rfc(rid))
        mcp = start_mcp(
            workspace_root=str(tmp_path), requirement_graph=graph, _return_app=True
        )
        armed.armed = True

        result = await mcp.call_tool("ivy_coverage", {"mode": "gaps"})

        assert armed.fired == 1, "the coverage tool never took the id's hash"
        uncovered = json.loads(_text_of(result))["uncoveredRfcRequirements"]
        assert [r["id"] for r in uncovered] == ["probe:1.1", "probe:2.2", "probe:3.3"]
        assert "probe:9.9" in graph.snapshot().rfc_requirements
