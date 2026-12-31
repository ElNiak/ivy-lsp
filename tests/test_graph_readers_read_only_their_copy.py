"""A requirement-graph reader outside the graph reads only its copy.

Every reader outside the graph's own classes takes one copy of the graph per
call (``snapshot()``) and reads the graph's tables and edges from that copy, so
one call sees one moment of the graph. Each case here hands its reader a
stand-in for the live graph. Armed, the stand-in answers ``snapshot()``,
``node_id_for``, ``protocol_of`` and the scope methods, the reads a copy holds
no table for, and records every other attribute the reader takes from it,
letting the read through; the case then fails, naming every recorded read. It
records rather than raises because some readers run inside a ``try``/``except``
(the modelReady notification's), where a raise would show only as a missing
notification.

Each case also checks its reader's answer, so a reader that returns early
cannot pass having read nothing. A census of the engine's source lists every
function outside the graph's own modules that takes a copy: a reader with no
case here fails it, and so does a case whose reader no longer takes one.
"""

from __future__ import annotations

import ast
import asyncio
import json
import os
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Set, Tuple

import pytest
from lsprotocol import types as lsp

import ivy_lsp
from ivy_lsp.core.coverage_hints import compute_coverage_hints
from ivy_lsp.lsp.bulk_orchestrator import BulkOrchestrationMixin
from ivy_lsp.lsp.commands_extended import register_extended_commands
from ivy_lsp.lsp.completion import compute_semantic_completions, get_completions
from ivy_lsp.lsp.diagnostics.compute import compute_requirement_diagnostics
from ivy_lsp.lsp.ui.code_lens import compute_code_lenses
from ivy_lsp.lsp.visualization import (
    handle_action_requirements,
    handle_model_summary_table,
)
from ivy_lsp.lsp.viz_coverage import handle_coverage_gaps
from ivy_lsp.lsp.viz_graphs import (
    handle_action_dependency_graph,
    handle_layered_overview,
    handle_state_machine_view,
)
from ivy_lsp.lsp.viz_suggestions import handle_smart_suggestions
from ivy_lsp.mcp.tools.model_information import requirement_records
from ivy_lsp.mcp.tools.search import build_corpus
from tests.helpers.indexed_graphs import (
    MANIFEST_TEXT,
    OPENER_TEXT,
    TWO_MONITORS_TEXT,
    WiredModule,
    two_monitor_entries,
    write_file,
)
from tests.helpers.mcp_helpers import extract_text
from tests.helpers.session_requirements import REQUIREMENTS, RFC, session_workspace

pytestmark = pytest.mark.unit

# The reads a copy cannot serve: a node id and a protocol come from a path, and
# the scope methods (ScopedRequirementModel's readers) read tables the copy does
# not hold.
ALLOWED = frozenset(
    {
        "snapshot",
        "node_id_for",
        "protocol_of",
        "has_test_scope",
        "get_test_scope",
        "list_test_files",
        "iter_test_scopes",
        "is_test_entry_point",
        "list_test_entry_points",
        "enclosing_scope_of_kind",
        "tester_target",
        "check_target",
        "get_active_scope",
        "get_tests_for_file",
        "get_scoped_requirements",
        "get_scoped_counts",
        "get_scoped_nct_counts",
    }
)


class OneCopyOnly:
    """A stand-in for the live graph: once armed, it records reads outside ALLOWED."""

    def __init__(self, graph: Any) -> None:
        object.__setattr__(self, "live", graph)
        object.__setattr__(self, "armed", False)
        object.__setattr__(self, "recorded", [])

    @property  # type: ignore[misc]
    def __class__(self) -> type:
        """The live graph's class, so a reader's ``isinstance`` check picks its path."""
        return type(object.__getattribute__(self, "live"))

    def __getattr__(self, name: str) -> Any:
        """Forward a read to the live graph, recording it when armed and not ALLOWED."""
        if object.__getattribute__(self, "armed") and name not in ALLOWED:
            object.__getattribute__(self, "recorded").append(name)
        return getattr(object.__getattribute__(self, "live"), name)

    def __setattr__(self, name: str, value: Any) -> None:
        """Arm or disarm the stand-in; forward any other write to the live graph."""
        if name == "armed":
            object.__setattr__(self, name, value)
        else:
            setattr(object.__getattribute__(self, "live"), name, value)


class _IndexerView:
    """The indexer, with the stand-in as its requirement graph."""

    def __init__(self, indexer: Any, graph: Any) -> None:
        object.__setattr__(self, "wrapped", indexer)
        object.__setattr__(self, "requirement_graph", graph)

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "wrapped"), name)


class _LensCommands:
    """The server surface the code lens's commands read; it records their handlers."""

    def __init__(self, indexer: Any) -> None:
        self.indexer = indexer
        self.handlers: Dict[str, Callable[..., Any]] = {}

    def feature(self, name: str, *_options: Any) -> Callable[..., Any]:
        def register(handler: Callable[..., Any]) -> Callable[..., Any]:
            self.handlers[name] = handler
            return handler

        return register


def _check_the_record(stand_in: OneCopyOnly) -> None:
    recorded = object.__getattribute__(stand_in, "recorded")
    assert (
        recorded == []
    ), f"read the live graph's {sorted(set(recorded))} outside its copy"


def _only_its_copy(stand_in: OneCopyOnly, call: Callable[[], Any]) -> Any:
    stand_in.armed = True
    try:
        result = call()
    finally:
        stand_in.armed = False
    _check_the_record(stand_in)
    return result


async def _only_its_copy_async(stand_in: OneCopyOnly, call: Any) -> Any:
    stand_in.armed = True
    try:
        result = await call
    finally:
        stand_in.armed = False
    _check_the_record(stand_in)
    return result


@pytest.fixture
def ws(tmp_path, parse_workers):
    write_file(str(tmp_path), "testproto_requirements.yaml", MANIFEST_TEXT)
    return two_monitor_entries(tmp_path, parse_workers)


@pytest.fixture
def stand_in(ws):
    return OneCopyOnly(ws.indexer.requirement_graph)


@pytest.fixture
def view(ws, stand_in):
    return _IndexerView(ws.indexer, stand_in)


def _opener(ws) -> str:
    """A document beside the second entry point; each case gives a reader its text."""
    return os.path.join(ws.root, "p_tests", "opener.ivy")


# The LSP visualisation handlers, each with the params its case sends.
_VISUALIZATIONS: List[Tuple[Callable[..., Any], Dict[str, Any]]] = [
    (handle_action_requirements, {}),
    (handle_model_summary_table, {}),
    (handle_coverage_gaps, {}),
    (handle_action_dependency_graph, {}),
    (handle_state_machine_view, {}),
    (handle_layered_overview, {}),
    (handle_smart_suggestions, {"actionName": "recv"}),
]


class TestEachReaderReadsOnlyItsCopy:
    def test_the_include_lens(self, ws, stand_in, view):
        opener = _opener(ws)
        lenses = _only_its_copy(
            stand_in, lambda: compute_code_lenses(view, opener, OPENER_TEXT)
        )
        assert [lens.command.title for lens in lenses] == [
            "brings 2 requirements into scope"
        ]

    def test_the_monitor_and_state_variable_lenses(self, ws, stand_in, view):
        lenses = _only_its_copy(
            stand_in,
            lambda: compute_code_lenses(view, ws.tests[1], TWO_MONITORS_TEXT),
        )
        titles = [lens.command.title for lens in lenses]
        assert any("require" in t for t in titles), titles
        assert any(t.startswith("read by") for t in titles), titles

    def test_the_monitor_completions(self, ws, stand_in):
        rows = ws.indexer.requirement_graph.snapshot().requirements.values()
        line = min(r.line for r in rows if r.file == ws.tests[1])
        items = _only_its_copy(
            stand_in,
            lambda: compute_semantic_completions(stand_in, ws.tests[1], line, "before"),
        )
        assert items

    def test_the_keyword_completions(self, ws, stand_in, view):
        result = _only_its_copy(
            stand_in,
            lambda: get_completions(
                view,
                ws.tests[1],
                lsp.Position(line=0, character=7),
                ["before "],
                stand_in,
            ),
        )
        assert {"go", "recv"} <= {item.label for item in result.items}

    def test_the_requirement_diagnostics(self, ws, stand_in, view):
        opener = _opener(ws)
        diags = _only_its_copy(
            stand_in,
            lambda: compute_requirement_diagnostics(OPENER_TEXT, opener, view),
        )
        assert any(d.message.startswith("Brings 2 requirements") for d in diags)

    def test_the_coverage_hints(self, ws, stand_in):
        hints = _only_its_copy(
            stand_in, lambda: compute_coverage_hints(stand_in, ws.tests[1])
        )
        assert any(h.code == "ivy.require.deadGuard" for h in hints)

    def test_the_unused_state_variable_hint(self, tmp_path):
        """A read-only individual gets no hint, and the reader must visit it to know.

        Only its READS edge keeps the hint away.
        """
        wired = WiredModule(tmp_path)
        stand_in = OneCopyOnly(wired.graph)
        hints = _only_its_copy(
            stand_in, lambda: compute_coverage_hints(stand_in, wired.module)
        )
        assert not [
            h
            for h in hints
            if h.code == "ivy.state.unusedStateVar" and "ready" in h.message
        ]

    def test_the_search_corpus(self, ws, stand_in):
        corpus = _only_its_copy(stand_in, lambda: build_corpus(stand_in, ws.root))
        own = os.path.relpath(ws.tests[1], ws.root)
        assert len([row for row in corpus if row["file"] == own]) == 2

    def test_the_model_ready_counts(self, ws, stand_in, view):
        sent: List[Any] = []
        server = SimpleNamespace(
            _shutdown_event=threading.Event(),
            _indexer=view,
            _t1t2_counts=None,
            _t3_counts=None,
            protocol=SimpleNamespace(
                notify=lambda method, payload: sent.append(payload)
            ),
        )
        _only_its_copy(
            stand_in,
            lambda: BulkOrchestrationMixin._send_model_ready_notification(server),
        )
        assert sent and sent[0]["requirementCount"] == 4

    def test_the_property_details(self, tmp_path):
        wired = WiredModule(tmp_path)
        stand_in = OneCopyOnly(wired.graph)
        host = _LensCommands(_IndexerView(wired.indexer, stand_in))
        register_extended_commands(host)
        show = host.handlers["ivy.showPropertyDetails"]
        prop_id = f"{wired.module}:20"
        reply = _only_its_copy(
            stand_in, lambda: asyncio.run(show({"propertyId": prop_id}))
        )
        assert (reply["id"], reply["kind"]) == (prop_id, "axiom")

    def test_the_model_information_lines(self, tmp_path):
        _session, _frame, _test, annotations, graph = session_workspace(tmp_path)
        stand_in = OneCopyOnly(graph)
        records = _only_its_copy(
            stand_in,
            lambda: requirement_records(
                REQUIREMENTS, RFC, "6.1", annotations, stand_in
            ),
        )
        kinds = {
            (Path(site["file"]).name, site["line"]): site["kind"]
            for record in records
            for site in record["assertions"]
        }
        assert kinds[("a_session.ivy", 8)] == "require"

    @pytest.mark.parametrize(
        "handler, params",
        _VISUALIZATIONS,
        ids=lambda v: getattr(v, "__name__", "params"),
    )
    def test_the_visualizations(self, ws, stand_in, view, handler, params):
        server = SimpleNamespace(
            indexer=view,
            initializing=False,
            workspace_root=str(ws.root),
            exclude_paths=(),
        )
        result = _only_its_copy(stand_in, lambda: handler(server, params))
        assert isinstance(result, dict) and "error" not in result, result


class TestEachToolReadsOnlyItsCopy:
    @pytest.mark.asyncio
    async def test_the_extraction_tiers(self, tmp_path, parse_workers):
        from ivy_lsp.mcp.startup import start_mcp

        write_file(str(tmp_path), "testproto_requirements.yaml", MANIFEST_TEXT)
        ws = two_monitor_entries(tmp_path, parse_workers, count=1)
        stand_in = OneCopyOnly(ws.indexer.requirement_graph)
        mcp = start_mcp(
            workspace_root=ws.root, requirement_graph=stand_in, _return_app=True
        )
        result = await _only_its_copy_async(
            stand_in, mcp.call_tool("ivy_coverage", {"mode": "matrix"})
        )
        assert json.loads(extract_text(result))["extraction_tiers"] == ["ast"]

    @pytest.mark.asyncio
    async def test_the_search_note(self, tmp_path, parse_workers):
        from ivy_lsp.mcp.startup import start_mcp

        ws = two_monitor_entries(tmp_path, parse_workers)
        stand_in = OneCopyOnly(ws.indexer.requirement_graph)
        mcp = start_mcp(
            workspace_root=ws.root, requirement_graph=stand_in, _return_app=True
        )
        result = await _only_its_copy_async(
            stand_in, mcp.call_tool("ivy_search", {"q": "go"})
        )
        assert "carries an RFC description" in extract_text(result)


# Every function outside the graph's own modules that takes a copy of the graph,
# by its file under ``ivy_lsp/``, and the cases here that hand it the stand-in.
READERS: Dict[Tuple[str, str], Tuple[str, ...]] = {
    ("core/coverage_hints.py", "compute_coverage_hints"): (
        "test_the_coverage_hints",
        "test_the_unused_state_variable_hint",
    ),
    ("lsp/bulk_orchestrator.py", "_send_model_ready_notification"): (
        "test_the_model_ready_counts",
    ),
    ("lsp/commands_extended.py", "_handle_show_property_details"): (
        "test_the_property_details",
    ),
    ("lsp/completion.py", "_after_keyword_completions"): (
        "test_the_keyword_completions",
    ),
    ("lsp/completion.py", "compute_semantic_completions"): (
        "test_the_monitor_completions",
    ),
    ("lsp/diagnostics/compute.py", "compute_requirement_diagnostics"): (
        "test_the_requirement_diagnostics",
    ),
    ("lsp/ui/code_lens.py", "compute_code_lenses"): (
        "test_the_include_lens",
        "test_the_monitor_and_state_variable_lenses",
    ),
    ("lsp/visualization.py", "handle_action_requirements"): (
        "test_the_visualizations[handle_action_requirements]",
    ),
    ("lsp/visualization.py", "handle_model_summary_table"): (
        "test_the_visualizations[handle_model_summary_table]",
    ),
    ("lsp/viz_coverage.py", "handle_coverage_gaps"): (
        "test_the_visualizations[handle_coverage_gaps]",
    ),
    ("lsp/viz_graphs.py", "handle_action_dependency_graph"): (
        "test_the_visualizations[handle_action_dependency_graph]",
    ),
    ("lsp/viz_graphs.py", "handle_layered_overview"): (
        "test_the_visualizations[handle_layered_overview]",
    ),
    ("lsp/viz_graphs.py", "handle_state_machine_view"): (
        "test_the_visualizations[handle_state_machine_view]",
    ),
    ("lsp/viz_suggestions.py", "handle_smart_suggestions"): (
        "test_the_visualizations[handle_smart_suggestions]",
    ),
    ("mcp/tools/model_information.py", "_nodes_by_line"): (
        "test_the_model_information_lines",
    ),
    ("mcp/tools/search.py", "build_corpus"): ("test_the_search_corpus",),
    ("mcp/tools/search.py", "ivy_search"): ("test_the_search_note",),
    ("mcp/tools/traceability.py", "_extraction_tiers"): ("test_the_extraction_tiers",),
}

_PACKAGE_DIR = Path(ivy_lsp.__file__).resolve().parent
# The graph's own modules, whose readers take its lock instead of a copy.
_THE_GRAPHS_OWN = frozenset(
    {"core/analysis/requirement_graph.py", "core/analysis/test_scope.py"}
)
# Receivers of a ``snapshot()`` that is not the requirement graph's.
_NOT_THE_GRAPH = frozenset({"_registry", "stored_index_load"})


def _own_calls(fn: ast.AST) -> List[ast.Call]:
    """The calls in *fn*'s own body, none in a function nested in it."""
    calls: List[ast.Call] = []
    pending = list(ast.iter_child_nodes(fn))
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if isinstance(node, ast.Call):
            calls.append(node)
        pending.extend(ast.iter_child_nodes(node))
    return calls


def _takes_a_copy(call: ast.Call) -> bool:
    func = call.func
    if not (isinstance(func, ast.Attribute) and func.attr == "snapshot"):
        return False
    receiver = func.value
    if isinstance(receiver, ast.Attribute):
        return receiver.attr not in _NOT_THE_GRAPH
    if isinstance(receiver, ast.Name):
        return receiver.id not in _NOT_THE_GRAPH
    return True


def _readers_taking_a_copy() -> Set[Tuple[str, str]]:
    """Each function outside the graph's own modules that calls ``snapshot()``."""
    found: Set[Tuple[str, str]] = set()
    for path in sorted(_PACKAGE_DIR.rglob("*.py")):
        rel = path.relative_to(_PACKAGE_DIR).as_posix()
        source = path.read_text(encoding="utf-8")
        if rel in _THE_GRAPHS_OWN or ".snapshot()" not in source:
            continue
        for fn in ast.walk(ast.parse(source)):
            if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(
                _takes_a_copy(call) for call in _own_calls(fn)
            ):
                found.add((rel, fn.name))
    return found


def _case_ids() -> Set[str]:
    """Every case of the two classes above, a parametrised one by its id."""
    ids: Set[str] = set()
    for cls in (TestEachReaderReadsOnlyItsCopy, TestEachToolReadsOnlyItsCopy):
        ids.update(name for name in vars(cls) if name.startswith("test_"))
    ids.discard("test_the_visualizations")
    ids.update(
        f"test_the_visualizations[{handler.__name__}]"
        for handler, _params in _VISUALIZATIONS
    )
    return ids


class TestEveryReaderHasItsCase:
    def test_every_function_that_takes_a_copy_has_a_case(self):
        found = _readers_taking_a_copy()
        unmapped = sorted(found - READERS.keys())
        gone = sorted(READERS.keys() - found)
        assert not unmapped, (
            f"these take a copy of the graph and have no case here: {unmapped}; "
            "add a case handing each the stand-in, and its READERS entry"
        )
        assert not gone, f"these no longer take a copy of the graph: {gone}"

    def test_every_case_a_reader_names_exists(self):
        named = {case for cases in READERS.values() for case in cases}
        assert sorted(named - _case_ids()) == []
