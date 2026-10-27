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
"""

from __future__ import annotations

import os
import threading
from types import SimpleNamespace
from typing import Any, Callable, List, Optional, Set

import pytest

from ivy_lsp.core.analysis.light_mode_extractor import extract_requirements_light
from ivy_lsp.core.analysis.requirement_graph import EdgeType, PropertyNode
from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel
from ivy_lsp.core.coverage_hints import compute_coverage_hints
from ivy_lsp.core.indexer import scope_manager
from ivy_lsp.core.indexer.include_resolver import IncludeResolver
from ivy_lsp.core.indexer.parallel_indexer import ParallelDeepIndexer, WorkerResult
from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer
from ivy_lsp.core.parsing.fallback_parser import FallbackOnlyParser
from ivy_lsp.infra.config import reset_config

pytestmark = pytest.mark.unit

WAIT = 10.0
WINDOW = 0.5
DEEP_INDEX_THREAD = "ivy-deep-index"
WIRING = frozenset({EdgeType.READS, EdgeType.DEPENDS_ON, EdgeType.PROPAGATED_FROM})
UNUSED_STATE_VAR = "ivy.state.unusedStateVar"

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

    def __init__(self, root, parser, count: int) -> None:
        self.root = os.path.realpath(root)
        self.tests = [
            _write(self.root, f"p_tests/t{i}_test.ivy", _ENTRY_TEXT)
            for i in range(count)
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
        """The hint reads a state variable's edges after a re-wire has begun.

        The hint asks for ``ready``'s outgoing edges, then its incoming ones;
        between the two, a re-wire starts on another thread and stops after
        its clear. The incoming read must wait for the re-wire's hold to end.
        """
        ws = _Wired(tmp_path)
        assert ws.unused_hints() == []
        ready = ws.graph.node_id_for(ws.module, "ready")
        assert ready in ws.graph.state_vars
        at_the_clear = threading.Event()
        proceed = threading.Event()
        writer_window: List[bool] = []
        wire = ws.graph.wire_state_var_edges

        def wire_after_a_pause(*args: Any, **kwargs: Any) -> Any:
            at_the_clear.set()
            writer_window.append(proceed.wait(WINDOW))
            return wire(*args, **kwargs)

        monkeypatch.setattr(ws.graph, "wire_state_var_edges", wire_after_a_pause)
        writer = threading.Thread(target=ws.rebuild, daemon=True, name="re-wire")
        outgoing = ws.graph.get_outgoing_edges

        def outgoing_then_a_rewire(node_id: str) -> Any:
            edges = outgoing(node_id)
            if node_id == ready and not at_the_clear.is_set():
                writer.start()
                assert at_the_clear.wait(WAIT), "the re-wire never started"
            return edges

        monkeypatch.setattr(ws.graph, "get_outgoing_edges", outgoing_then_a_rewire)

        hints = ws.unused_hints()
        proceed.set()
        writer.join(WAIT)

        assert not writer.is_alive(), "the re-wire never finished"
        assert hints == []
        assert writer_window == [False]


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
