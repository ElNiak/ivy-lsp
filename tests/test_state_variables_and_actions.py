"""Which declarations are state variables and actions, and who writes them.

A state variable is a name declared by ``relation``, ``function``, ``individual``,
``var`` or ``parameter``; one defined by an ``=`` body, ``definition`` or ``derived``
is not. An action is a name declared by ``action``, ``import action`` or
``export action``. Both are read off the row's declaration keyword, at any depth, on
every reading, and every build of a requirement graph asks the same two predicates.
A graph also holds each target a monitor or a requirement names, as an action. An
assignment to a state variable is an edge from the action whose body, or whose
monitor's body, holds it.
"""

from __future__ import annotations

import gzip
import json
import os
import shutil
from pathlib import Path
from typing import Any, List

import pytest
from lsprotocol.types import SymbolKind

from ivy_lsp.core.analysis.requirement_graph import EdgeType, RequirementGraph
from ivy_lsp.core.indexer.include_resolver import IncludeResolver
from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer
from ivy_lsp.core.parsing.fallback_parser import FallbackOnlyParser
from ivy_lsp.core.parsing.symbols import (
    DECL_KEYWORDS,
    LOCAL_VAR_KEYWORD,
    IvySymbol,
    is_action,
    is_state_variable,
    iter_qualified_rows,
)
from ivy_lsp.core.parsing.tiered_extractor import TieredExtractor
from ivy_lsp.lsp.viz_graphs import (
    handle_action_dependency_graph,
    handle_state_machine_view,
)
from tests.helpers.graph_producers import (
    build_stored_graphs,
    language_server_indexer,
    mcp_build_graph,
    stored_graph,
)
from tests.helpers.graph_views import GraphServer
from tests.helpers.mcp_helpers import get_mcp_app
from tests.helpers.reply import app_payload

pytestmark = pytest.mark.unit

EVERY_KEYWORD = """#lang ivy1.7
type t
type color = {red, green}
alias again = t
relation rel(X:t)
relation rel_body(X:t) = X = X
function fun(X:t) : t
function fun_body(X:t) : t = X
individual ind : t
var varied : t
parameter par : t
parameter par_default : bool = true
derived der(X:t) = X = ind
action act(x:t) = {
    var held := x;
    held := x
}
import action imported(x:t)
export action exported(x:t)
object o = {
    relation inside(X:t)
    action deep(x:t) = {
        inside(x) := true
    }
}
before act {
    require x = ind
}
implement imported {
}
property [prop] X:t = X
"""

STATE = ["fun", "ind", "par", "par_default", "rel", "varied"]
ACTIONS = ["act", "exported", "imported"]


def _names(tier: int, admits: Any) -> List[str]:
    result = TieredExtractor().extract(EVERY_KEYWORD, "every.ivy", force_tier=tier)
    assert result.tier_used == tier, result.errors
    return sorted(q for q, row in iter_qualified_rows(result.symbols) if admits(row))


class TestThePredicates:
    @pytest.mark.parametrize("tier", [1, 2])
    def test_the_state_variables_of_a_file(self, tier):
        assert _names(tier, is_state_variable) == sorted([*STATE, "o.inside"])

    @pytest.mark.parametrize("tier", [1, 2])
    def test_the_actions_of_a_file(self, tier):
        assert _names(tier, is_action) == sorted([*ACTIONS, "o.deep"])

    def test_the_pattern_scan_reads_them_unqualified(self):
        # Its rows hold no scope, so a nested name is the last part alone.
        assert _names(3, is_state_variable) == sorted([*STATE, "inside"])
        assert _names(3, is_action) == sorted([*ACTIONS, "deep"])

    def test_no_keyword_is_both_and_a_local_is_neither(self):
        def _row(keyword: str) -> IvySymbol:
            place = (0, 0, 0, 1)
            return IvySymbol("x", SymbolKind.Variable, place, decl_keyword=keyword)

        rows = [_row(keyword) for keyword in DECL_KEYWORDS]
        assert not [r for r in rows if is_state_variable(r) and is_action(r)]
        assert LOCAL_VAR_KEYWORD in DECL_KEYWORDS
        assert not is_state_variable(_row(LOCAL_VAR_KEYWORD))
        assert not is_action(_row(LOCAL_VAR_KEYWORD))


P = "protocol-testing/p/p_stack/p_model.ivy"
P_MONITORS = "protocol-testing/p/p_stack/p_monitors.ivy"
Q = "protocol-testing/q/q_stack/q_model.ivy"

MODEL = """#lang ivy1.7

type t

relation seen(X:t)
individual count : t
parameter limit : t
function pure(X:t) : t = X

action send(x:t) = {
    seen(x) := true;
    count := x
}

object conn = {
    individual state : t
    action step(x:t) = {
        state := x;
        require seen(x) & state = count
    }
    action reset = {
        var last := state;
        last := count;
        state := last
    }
    before send {
        require state = x
    }
    after step {
        require state = x
    }
}

module counter = {
    individual held : t
    action tick(x:t) = {
        held := x
    }
}
instance first : counter

after init {
    seen(X) := false;
    count := limit
}
"""
MONITORS = """#lang ivy1.7

include p_model

before send {
    require pure(x) = count & x ~= limit
}

after conn.step {
    count := x
}
"""


@pytest.fixture
def workspace(tmp_path) -> Path:
    """Two protocols with one model each, and a file of monitors in the first."""
    root = Path(os.path.realpath(tmp_path)) / "ws"
    for rel, text in ((P, MODEL), (P_MONITORS, MONITORS), (Q, MODEL)):
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return root


def _nodes(root: Path, graph: Any) -> dict:
    """What a graph says of its nodes, with each file named from *root*."""
    shown: dict = {"dropped": graph.dropped_writes}
    for kind in ("actions", "state_vars"):
        shown[kind] = {
            nid: (os.path.relpath(n.file, root), n.line, n.start_col, n.end_col)
            for nid, n in getattr(graph.snapshot(), kind).items()
        }
    shown["edges"] = sorted(
        (os.path.relpath(s, root), t.value, d)
        for s, t, d in graph.snapshot().edges
        if t in (EdgeType.READS, EdgeType.CONSTRAINS)
    )
    shown["writes"] = sorted((s, d) for s, t, d in graph.edges if t == EdgeType.WRITES)
    shown["write_sites"] = {
        ends: sorted((os.path.relpath(file, root), line) for file, line in sites)
        for ends, sites in graph.write_sites.items()
    }
    return shown


@pytest.fixture
def graphs(workspace) -> dict:
    """What the graph of each build says of the one workspace."""
    server = language_server_indexer(workspace).requirement_graph
    build_stored_graphs(workspace)
    return {
        "the Language Server's": _nodes(workspace, server),
        "the MCP process's": _nodes(workspace, mcp_build_graph(workspace)),
        "the stored": _nodes(workspace, stored_graph(workspace)),
    }


class TestEveryBuildReadsTheSameNodes:
    def test_the_builds_agree(self, graphs):
        first, *others = graphs.values()
        for other in others:
            assert other == first

    def test_the_state_variables_are_the_declared_ones(self, graphs):
        for shown in graphs.values():
            assert sorted(shown["state_vars"]) == sorted(
                f"{proto}/{name}"
                for proto in "pq"
                for name in ("seen", "count", "limit", "conn.state", "first.held")
            )

    def test_the_actions_are_the_declared_ones_and_the_targets(self, graphs):
        for shown in graphs.values():
            assert sorted(shown["actions"]) == sorted(
                f"{proto}/{name}"
                for proto in "pq"
                for name in ("send", "conn.step", "conn.reset", "first.tick", "init")
            )
            # The model declares it; the file of monitors sorts after.
            assert shown["actions"]["p/conn.step"][:2] == (P, 16)

    def test_a_requirement_reads_the_variables_its_text_names(self, graphs):
        for shown in graphs.values():
            reads = {(s, d) for s, t, d in shown["edges"] if t == EdgeType.READS.value}
            assert {d for s, d in reads if s == f"{P_MONITORS}:5:0"} == {
                "p/count",
                "p/limit",
            }
            assert {d for s, d in reads if s == f"{P}:18:0"} == {
                "p/seen",
                "p/conn.state",
                "p/count",
            }

    def test_an_action_writes_the_variables_its_bodies_assign(self, graphs):
        for shown in graphs.values():
            assert shown["write_sites"] == {
                ("p/send", "p/seen"): [(P, 10)],
                ("p/send", "p/count"): [(P, 11)],
                ("p/conn.step", "p/conn.state"): [(P, 17)],
                ("p/conn.reset", "p/conn.state"): [(P, 23)],
                ("p/conn.step", "p/count"): [(P_MONITORS, 9)],
                ("p/first.tick", "p/first.held"): [(P, 39)],
                ("p/init", "p/seen"): [(P, 42)],
                ("p/init", "p/count"): [(P, 43)],
                ("q/send", "q/seen"): [(Q, 10)],
                ("q/send", "q/count"): [(Q, 11)],
                ("q/conn.step", "q/conn.state"): [(Q, 17)],
                ("q/conn.reset", "q/conn.state"): [(Q, 23)],
                ("q/first.tick", "q/first.held"): [(Q, 39)],
                ("q/init", "q/seen"): [(Q, 42)],
                ("q/init", "q/count"): [(Q, 43)],
            }
            assert shown["writes"] == sorted(shown["write_sites"])
            # ``last`` is a local, assigned once in each protocol's model.
            assert shown["dropped"] == {"not_state": 2, "outside_action": 0}


class TestAnActionThatOnlyMonitorsName:
    """No row declares ``init`` or ``far``, so the lowest place that names one is it."""

    LOW = "protocol-testing/p/b.ivy"
    HIGH = "protocol-testing/p/z.ivy"
    TEXT = """#lang ivy1.7
action f
after init {
    call f
}
before far {
    require true
}
"""

    @pytest.fixture
    def root(self, tmp_path) -> Path:
        root = Path(os.path.realpath(tmp_path)) / "ws"
        for rel, text in ((self.LOW, "#lang ivy1.7\n"), (self.HIGH, self.TEXT)):
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        return root

    def test_its_node_stands_where_the_monitor_does(self, root):
        # ``init``'s body holds no requirement and no assignment to place it by.
        graph = language_server_indexer(root).requirement_graph
        assert _nodes(root, graph)["actions"] == {
            "p/f": (self.HIGH, 1, 0, 8),
            "p/init": (self.HIGH, 2, 0, 12),
            "p/far": (self.HIGH, 5, 0, 12),
        }

    def test_its_node_moves_to_a_lower_file_that_gains_a_monitor(self, root):
        indexer = language_server_indexer(root)
        low = root / self.LOW
        low.write_text("#lang ivy1.7\nafter init {\n}\n")
        path = str(low)
        indexer.reindex_own_file(path, indexer.next_reindex_generation(path))

        live = _nodes(root, indexer.requirement_graph)["actions"]
        assert live["p/init"][:2] == (self.LOW, 1)
        fresh = language_server_indexer(root).requirement_graph
        assert live == _nodes(root, fresh)["actions"]


class TestAStoredGraph:
    """An index holds the whole graph, named from the protocol's folder."""

    def test_a_moved_workspace_has_the_graph_of_its_own_files(self, workspace):
        build_stored_graphs(workspace)
        built = _nodes(workspace, stored_graph(workspace))
        for index in workspace.glob("protocol-testing/*/.ivy-index"):
            pickled = (index / "requirement_graph.pickle.gz").read_bytes()
            assert str(workspace).encode() not in gzip.decompress(pickled)
            assert str(workspace) not in (index / "requirements.json").read_text()

        moved = workspace.parent / "elsewhere" / "ws"
        shutil.copytree(workspace, moved)
        shutil.rmtree(workspace)

        assert _nodes(moved, stored_graph(moved)) == built

    def test_a_build_takes_an_unchanged_files_writes_from_the_index(self, workspace):
        build_stored_graphs(workspace)
        whole = _nodes(workspace, stored_graph(workspace))
        build_stored_graphs(workspace)
        assert _nodes(workspace, stored_graph(workspace)) == whole

        # A line that no file has shows whose rows the next build takes.
        index = workspace / "protocol-testing/p/.ivy-index/requirements.json"
        rows = json.loads(index.read_text())
        [stored] = [w for w in rows["p_stack/p_model.ivy"]["writes"] if w["line"] == 17]
        stored["line"] = 917
        index.write_text(json.dumps(rows))
        monitors = workspace / P_MONITORS
        monitors.write_text(monitors.read_text() + "before conn.reset { count := x }\n")
        build_stored_graphs(workspace)

        sites = _nodes(workspace, stored_graph(workspace))["write_sites"]
        assert sites == {
            **whole["write_sites"],
            ("p/conn.step", "p/conn.state"): [(P, 917)],
            ("p/conn.reset", "p/count"): [(P_MONITORS, 11)],
        }

    def test_a_malformed_assignment_costs_its_own_edge_alone(self, workspace, caplog):
        build_stored_graphs(workspace)
        whole = _nodes(workspace, stored_graph(workspace))
        index = workspace / "protocol-testing/p/.ivy-index/requirements.json"
        rows = json.loads(index.read_text())
        [stored] = [w for w in rows["p_stack/p_model.ivy"]["writes"] if w["line"] == 17]
        del stored["var"]
        index.write_text(json.dumps(rows))
        monitors = workspace / P_MONITORS
        monitors.write_text(monitors.read_text() + "\n")
        build_stored_graphs(workspace)

        assert "malformed assignment entry from p_stack/p_model.ivy" in caplog.text
        shown = _nodes(workspace, stored_graph(workspace))
        del whole["write_sites"][("p/conn.step", "p/conn.state")]
        assert shown["write_sites"] == whole["write_sites"]
        assert shown["edges"] == whole["edges"]

    def test_a_file_read_again_keeps_the_other_files_edges(self, workspace):
        build_stored_graphs(workspace)
        graph = stored_graph(workspace)
        model = str(workspace / P)

        graph.add_file_requirements(model, [])

        left = {(s, d): sites for (s, d), sites in graph.write_sites.items()}
        assert left[("p/conn.step", "p/count")] == [(str(workspace / P_MONITORS), 9)]
        assert not [f for sites in left.values() for f, _line in sites if f == model]


class TestTheScansGraph:
    """The lexer's reading of the same files, which a server starts from."""

    @pytest.fixture
    def scanned(self, workspace) -> WorkspaceIndexer:
        indexer = WorkspaceIndexer(
            str(workspace),
            FallbackOnlyParser(),
            IncludeResolver(str(workspace), ivy_include_path=str(workspace)),
        )
        indexer.index_workspace()
        return indexer

    def test_a_nested_declaration_has_its_whole_name(self, scanned):
        graph = scanned.requirement_graph
        assert "p/conn.state" in graph.state_vars
        assert "p/conn.step" in graph.actions
        assert "p/state" not in graph.state_vars

    def test_a_nested_monitor_adds_no_action_of_its_own(self, scanned):
        # ``after step`` in ``conn`` watches ``conn.step``, and ``before send`` there
        # watches ``send``.
        actions = scanned.requirement_graph.actions
        assert "p/step" not in actions
        assert "p/conn.send" not in actions

    def test_an_action_writes_the_state_of_the_object_around_it(self, scanned):
        graph = scanned.requirement_graph
        written = {(s, d) for s, t, d in graph.edges if t == EdgeType.WRITES}
        assert {(s, d) for s, d in written if s.startswith("q/")} == {
            ("q/send", "q/seen"),
            ("q/send", "q/count"),
            ("q/conn.step", "q/conn.state"),
            ("q/conn.reset", "q/conn.state"),
            ("q/counter.tick", "q/counter.held"),
            ("q/init", "q/seen"),
            ("q/init", "q/count"),
        }
        # ``last`` is a local, assigned once in each protocol's model.
        assert graph.dropped_writes == {"not_state": 2, "outside_action": 0}

    def test_a_declaration_that_goes_takes_its_node_with_it(self, scanned, workspace):
        path = str(workspace / P)
        Path(path).write_text(MODEL.replace("parameter limit : t\n", ""))
        scanned.reindex_own_file(path, scanned.next_reindex_generation(path))

        graph = scanned.requirement_graph
        assert "p/limit" not in graph.state_vars
        assert "q/limit" in graph.state_vars

    def test_a_reread_file_keeps_its_variables_until_the_wiring(
        self, scanned, workspace
    ):
        graph = scanned.requirement_graph
        before = dict(graph.state_vars)

        graph.add_file_requirements(str(workspace / P), [])

        assert graph.state_vars == before


class TestTheViews:
    """What a reader draws from a graph built from files."""

    @pytest.fixture
    def server(self, workspace) -> Any:
        graph = mcp_build_graph(workspace)
        return GraphServer(graph)

    def test_an_action_leads_to_those_whose_requirements_read_what_it_writes(
        self, server
    ):
        shown = handle_action_dependency_graph(
            server, {"protocolFilter": "protocol-testing/q/"}
        )
        assert {(e["source"], e["target"], e["label"]) for e in shown["edges"]} == {
            ("q/send", "q/conn.step", "count"),
            ("q/conn.step", "q/send", "state"),
            ("q/conn.reset", "q/send", "state"),
            ("q/conn.reset", "q/conn.step", "state"),
            ("q/init", "q/conn.step", "count"),
        }

    @pytest.mark.asyncio
    async def test_the_tool_shows_such_an_edge(self, workspace):
        app = get_mcp_app(str(workspace), mcp_build_graph(workspace))
        reply = await app.call_tool("ivy_visualize", {"mode": "dependencies"})
        shown = {(e["source"], e["target"]) for e in app_payload(reply)["edges"]}
        assert ("q/send", "q/conn.step") in shown
        assert ("p/conn.reset", "p/send") in shown

    def test_an_action_moves_the_state_it_reads_to_the_state_it_writes(self, server):
        shown = handle_state_machine_view(
            server, {"protocolFilter": "protocol-testing/q/"}
        )
        moves = {(t["source"], t["target"]) for t in shown["transitions"]}
        assert ("q/conn.state", "q/seen") in moves
        assert ("q/conn.state", "q/count") in moves
        # ``first.tick`` writes one that no requirement reads.
        assert ("q/first.held", "q/first.held") in moves


class TestTheWiring:
    def test_a_graph_with_no_rows_has_no_state_variable(self):
        graph = RequirementGraph()
        graph.wire_symbols([])
        assert graph.state_vars == {}
        assert graph.edges == []
