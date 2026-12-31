"""An action or a state variable is named within its protocol (engine-landing 191).

183's rulings: a node is identified by (protocol, qualified name) and its id is
``<protocol>/<qualified name>`` (R1, R5); a node shared within one protocol shows
the first declaration by real path, then the lowest line, whatever order the build
adds symbols in (R2); a lookup by name resolves in the asker's protocol (R4); every
reply entry for an action or a state variable carries ``protocol`` (R5); every
route that makes these nodes follows (R6). A file under no directory of
``protocol-testing/`` takes the workspace root's own name (191's P1).

The graphs here come through the routes that make them -- the Language Server's
scan and wiring, a replaced graph, the MCP process's live build, a compile -- so
that each test reads what those routes assemble.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple
from unittest.mock import MagicMock

import pytest
from lsprotocol.types import SymbolKind

from ivy_lsp.core.analysis.requirement_graph import EdgeType, RequirementNode
from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel, TestScope
from ivy_lsp.core.compilation.graph_enrichment import enrich_requirement_graph
from ivy_lsp.core.compilation.ir import ActionIR, CompiledModuleIR
from ivy_lsp.core.indexer.include_resolver import IncludeResolver
from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer
from ivy_lsp.core.parsing.fallback_parser import FallbackOnlyParser
from ivy_lsp.core.parsing.symbols import IvySymbol
from ivy_lsp.core.semantic.model import SemanticModel
from ivy_lsp.core.semantic.nodes import SymbolNode

SEND = """#lang ivy1.7

relation sent_flag
individual counter : bool

action send(x:bool) = {
    sent_flag := true;
    counter := x
}

before send {
    require ~sent_flag
}
"""

QUIC = "protocol-testing/quic/quic_stack/quic_send.ivy"
BGP = "protocol-testing/bgp/bgp_stack/bgp_send.ivy"
SYSTEM_MODEL = "protocol-testing/apt/apt_protocols/quic/quic_stack/quic_send.ivy"
APT_OWN = "protocol-testing/apt/apt_stack/apt_send.ivy"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _root(tmp_path: Path, name: str = "ws") -> Path:
    root = Path(os.path.realpath(tmp_path)) / name
    root.mkdir()
    return root


def _write(root: Path, rel: str, body: str = SEND) -> str:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)
    return str(path)


def _scan(root: Path) -> WorkspaceIndexer:
    """The Language Server's scan of *root*, with the fallback parser."""
    std = root.parent / "std"
    std.mkdir(exist_ok=True)
    resolver = IncludeResolver(str(root), ivy_include_path=str(std))
    indexer = WorkspaceIndexer(str(root), FallbackOnlyParser(), resolver)
    indexer.index_workspace()
    return indexer


def _bare_indexer(root: Path) -> WorkspaceIndexer:
    """An indexer of *root* that has scanned nothing: its graph is filled by hand."""
    for proto in ("quic", "bgp", "apt"):
        (root / "protocol-testing" / proto).mkdir(parents=True, exist_ok=True)
    return WorkspaceIndexer(str(root), MagicMock(), MagicMock())


def _graph_of(root: Path) -> Any:
    """The requirement graph the indexer of *root* holds, with nothing in it."""
    return _bare_indexer(root).requirement_graph


def _action(name: str, path: str, line: int) -> IvySymbol:
    return IvySymbol(
        name=name,
        kind=SymbolKind.Method,
        range=(line, 0, line, 10),
        file_path=path,
        decl_keyword="action",
    )


def _variable(name: str, path: str, line: int) -> IvySymbol:
    return IvySymbol(
        name=name,
        kind=SymbolKind.Variable,
        range=(line, 0, line, 10),
        file_path=path,
        decl_keyword="individual",
    )


def _reindex(indexer: WorkspaceIndexer, path: str) -> None:
    """Re-index one file as a save does, then the graph is wired again."""
    indexer.reindex_own_file(path, indexer.next_reindex_generation(path))


def _req(path: str, line: int, action: str, formula: str = "true") -> RequirementNode:
    return RequirementNode(
        id=f"{path}:{line}",
        kind="require",
        formula_text=formula,
        line=line,
        start_col=0,
        file=path,
        monitor_action=action,
        mixin_kind="before",
        extraction_tier="lexer",
    )


def _nodes_named(nodes: Dict[str, Any], qualified_name: str) -> List[Any]:
    return [n for n in nodes.values() if n.qualified_name == qualified_name]


class _FakeServer:
    def __init__(self, graph: Any, root: Path, model: Any = None) -> None:
        self.indexer = type("I", (), {"requirement_graph": graph})()
        self.initializing = False
        self.workspace_root = str(root)
        self.exclude_paths = ()
        self.semantic_model = model


def _declaring(*actions: Tuple[str, str, int]) -> SemanticModel:
    """A model declaring each ``(qualified name, file, line)`` action."""
    model = SemanticModel()
    for name, path, line in actions:
        model.update_file(
            path,
            [
                SymbolNode(
                    id=f"{path}:{line}:{name}",
                    name=name.rsplit(".", 1)[-1],
                    qualified_name=name,
                    kind="action",
                    file=path,
                    line=line,
                )
            ],
            [],
            "tier1",
        )
    return model


@pytest.fixture
def three_protocols(tmp_path):
    """quic, bgp, and apt (its own file and its system model of quic), scanned."""
    root = _root(tmp_path)
    paths = {rel: _write(root, rel) for rel in (QUIC, BGP, SYSTEM_MODEL, APT_OWN)}
    return root, paths, _scan(root)


# ---------------------------------------------------------------------------
# R1, R5: the scan names each node within its protocol
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestTheScanNamesEachNodeWithinItsProtocol:
    def test_each_protocol_declaring_a_name_has_its_own_action_node(
        self, three_protocols
    ):
        _root_, paths, indexer = three_protocols
        actions = indexer.requirement_graph.actions

        assert "send" not in actions
        for proto, rel in (("quic", QUIC), ("bgp", BGP), ("apt", SYSTEM_MODEL)):
            node = actions[f"{proto}/send"]
            assert node.protocol == proto
            assert node.file == paths[rel]
            assert (node.name, node.qualified_name) == ("send", "send")

    def test_apts_own_files_and_its_system_model_share_one_node(self, three_protocols):
        _root_, paths, indexer = three_protocols
        apt = _nodes_named(indexer.requirement_graph.actions, "send")
        apt = [n for n in apt if n.protocol == "apt"]

        # One node for apt (66's R6 within a protocol), on the first file by real
        # path ("apt_protocols" < "apt_stack") and its declaration's line, not the
        # monitor block's.
        assert [(n.file, n.line) for n in apt] == [(paths[SYSTEM_MODEL], 5)]

    def test_each_protocol_has_its_own_state_variable_nodes(self, three_protocols):
        _root_, paths, indexer = three_protocols
        state_vars = indexer.requirement_graph.state_vars

        for proto, rel in (("quic", QUIC), ("bgp", BGP)):
            node = state_vars[f"{proto}/counter"]
            assert node.protocol == proto
            assert node.file == paths[rel]
            assert (node.name, node.qualified_name) == ("counter", "counter")

    def test_a_requirement_constrains_its_own_protocols_action(self, three_protocols):
        _root_, paths, indexer = three_protocols
        graph = indexer.requirement_graph

        for proto, rel in (("quic", QUIC), ("bgp", BGP)):
            reqs = graph.get_requirements_for_action(f"{proto}/send")
            assert [r.file for r in reqs] == [paths[rel]]

    def test_reads_and_writes_reach_the_requirements_own_protocol(
        self, three_protocols
    ):
        _root_, paths, indexer = three_protocols
        graph = indexer.requirement_graph
        quic = paths[QUIC]

        reads = {d for s, t, d in graph.edges if t == EdgeType.READS and quic in s}
        writes = {
            d for s, t, d in graph.edges if t == EdgeType.WRITES and s == "quic/send"
        }
        assert reads == {"quic/sent_flag"}
        assert writes == {"quic/sent_flag", "quic/counter"}

    def test_a_workspace_that_is_one_protocol_directory_names_its_files_by_its_name(
        self, tmp_path
    ):
        # P1: a file under no directory of protocol-testing/ takes the workspace
        # root's own name, so a session opened at protocol-testing/quic/ names quic's
        # nodes as a session opened at the workspace root does.
        root = _root(tmp_path, "quic")
        _write(root, "quic_stack/quic_send.ivy")
        graph = _scan(root).requirement_graph

        assert "quic/send" in graph.actions
        assert graph.actions["quic/send"].protocol == "quic"
        assert "quic/counter" in graph.state_vars


# ---------------------------------------------------------------------------
# R2: a shared node shows its first declaration by real path, then line
# ---------------------------------------------------------------------------


FRAME = "frame.ack.handle"


@pytest.mark.unit
class TestASharedNodeShowsItsFirstDeclaration:
    def _paths(self, root: Path) -> tuple[str, str]:
        first = str(root / "protocol-testing/quic/quic_stack/a_frame.ivy")
        second = str(root / "protocol-testing/quic/quic_stack/b_frame.ivy")
        return first, second

    def test_the_same_action_symbols_in_two_orders_give_the_same_node(self, tmp_path):
        root = _root(tmp_path)
        first, second = self._paths(root)
        shown = []
        for order in ((first, 9), (second, 3)), ((second, 3), (first, 9)):
            graph = _graph_of(root)
            graph.populate_actions_from_symbols(
                [_action(FRAME, p, line) for p, line in order]
            )
            shown.append([(n.file, n.line) for n in _nodes_named(graph.actions, FRAME)])

        assert shown == [[(first, 9)], [(first, 9)]]

    def test_the_same_variable_symbols_in_two_orders_give_the_same_node(self, tmp_path):
        root = _root(tmp_path)
        first, second = self._paths(root)
        shown = []
        for order in ((first, 9), (second, 3)), ((second, 3), (first, 9)):
            graph = _graph_of(root)
            graph.populate_state_vars([_variable(FRAME, p, line) for p, line in order])
            shown.append(
                [(n.file, n.line) for n in _nodes_named(graph.state_vars, FRAME)]
            )

        assert shown == [[(first, 9)], [(first, 9)]]

    def test_the_lowest_line_of_one_file_is_shown(self, tmp_path):
        root = _root(tmp_path)
        first, _second = self._paths(root)
        graph = _graph_of(root)
        graph.populate_actions_from_symbols(
            [
                _action(FRAME, first, 12),
                _action(FRAME, first, 4),
            ]
        )

        assert [(n.file, n.line) for n in _nodes_named(graph.actions, FRAME)] == [
            (first, 4)
        ]

    def _two_declarers(self, tmp_path) -> tuple[WorkspaceIndexer, str, str]:
        root = _root(tmp_path)
        body = "#lang ivy1.7\n\naction handle = {}\n"
        first = _write(root, "protocol-testing/quic/quic_stack/a_frame.ivy", body)
        second = _write(root, "protocol-testing/quic/quic_stack/b_frame.ivy", body)
        return _scan(root), first, second

    def test_a_reindex_of_the_first_declarer_keeps_its_node(self, tmp_path):
        indexer, first, _second = self._two_declarers(tmp_path)

        # The save's re-index puts the file's symbols after the other file's.
        _reindex(indexer, first)

        handles = _nodes_named(indexer.requirement_graph.actions, "handle")
        assert [(n.file, n.line) for n in handles] == [(first, 2)]

    def test_a_reindex_that_drops_the_name_moves_the_node_to_the_next_declarer(
        self, tmp_path
    ):
        indexer, first, second = self._two_declarers(tmp_path)

        Path(first).write_text("#lang ivy1.7\n\naction other = {}\n")
        _reindex(indexer, first)

        handles = _nodes_named(indexer.requirement_graph.actions, "handle")
        assert [(n.file, n.line) for n in handles] == [(second, 2)]

    def test_a_declaration_replaces_a_monitor_target_node(self, tmp_path):
        root = _root(tmp_path)
        first, second = self._paths(root)
        graph = _graph_of(root)
        graph.add_file_requirements(second, [_req(second, 20, FRAME)])
        graph.populate_actions_from_symbols([])
        graph.populate_actions_from_symbols([_action(FRAME, first, 7)])

        assert [(n.file, n.line) for n in _nodes_named(graph.actions, FRAME)] == [
            (first, 7)
        ]


# ---------------------------------------------------------------------------
# R6: every route that makes these nodes
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestEveryRouteNamesNodesWithinTheirProtocol:
    def test_merge_from_keeps_both_protocols_nodes(self, tmp_path):
        root = _root(tmp_path)
        graphs = []
        for proto in ("quic", "bgp"):
            path = str(root / f"protocol-testing/{proto}/{proto}_send.ivy")
            graph = _graph_of(root)
            graph.populate_actions_from_symbols([_action("send", path, 5)])
            graphs.append(graph)
        merged = ScopedRequirementModel()
        for graph in graphs:
            merged.merge_from(graph)

        assert {"quic/send", "bgp/send"} <= set(merged.actions)

    def test_a_replaced_graph_is_wired_within_its_protocols(self, tmp_path):
        # The stored-index start replaces the indexer's graph, then wires it.
        root = _root(tmp_path)
        indexer = _bare_indexer(root)
        indexer.replace_requirement_graph(ScopedRequirementModel())
        path = str(root / "protocol-testing/quic/quic_send.ivy")
        graph = indexer.requirement_graph
        graph.populate_actions_from_symbols([_action("send", path, 5)])

        assert "quic/send" in graph.actions

    def _compile(self, path: str, *names: str) -> CompiledModuleIR:
        return CompiledModuleIR(
            actions={n: ActionIR(name=n, is_exported=True) for n in names},
            success=True,
            source_file=path,
        )

    def test_a_compile_found_action_is_named_in_the_compiled_tests_protocol(
        self, tmp_path
    ):
        root = _root(tmp_path)
        graph = _graph_of(root)
        test = str(root / "protocol-testing/quic/quic_tests/quic_server_test.ivy")
        enrich_requirement_graph(graph, self._compile(test, FRAME))

        node = graph.actions[f"quic/{FRAME}"]
        assert node.protocol == "quic"
        assert f"quic/{FRAME}" in graph.compile_found_ids()

    def test_another_protocols_parsed_action_does_not_hide_a_compile_found_one(
        self, tmp_path
    ):
        root = _root(tmp_path)
        graph = _graph_of(root)
        bgp = str(root / "protocol-testing/bgp/bgp_stack/bgp_frame.ivy")
        graph.populate_actions_from_symbols([_action(FRAME, bgp, 3)])
        test = str(root / "protocol-testing/quic/quic_tests/quic_server_test.ivy")
        enrich_requirement_graph(graph, self._compile(test, FRAME))

        assert graph.compile_found_ids() == {f"quic/{FRAME}"}
        assert graph.actions[f"bgp/{FRAME}"].file == bgp

    def test_the_mcp_live_route_names_nodes_within_their_protocol(self, tmp_path):
        from ivy_lsp.mcp.model_builder import build_requirement_graph

        root = _root(tmp_path)
        _write(root, QUIC)
        _write(root, BGP)
        graph = build_requirement_graph(
            root=str(root),
            ivy_files=[QUIC, BGP],
            resolver=None,
            include_paths=[],
            exclude_dirs=frozenset(),
        )

        for proto in ("quic", "bgp"):
            assert graph.actions[f"{proto}/send"].protocol == proto
            assert graph.state_vars[f"{proto}/counter"].protocol == proto
        quic = str(root / QUIC)
        reads = {d for s, t, d in graph.edges if t == EdgeType.READS and quic in s}
        assert reads == {"quic/sent_flag"}


# ---------------------------------------------------------------------------
# R4: a lookup by name resolves in the asker's protocol
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestALookupByNameResolvesInTheAskersProtocol:
    def test_a_formula_reads_only_its_own_protocols_names(self, tmp_path):
        root = _root(tmp_path)
        quic = _write(
            root,
            "protocol-testing/quic/quic_stack/quic_reads.ivy",
            "#lang ivy1.7\n\naction a = {}\n\nbefore a {\n    require bgp_flag\n}\n",
        )
        _write(
            root,
            "protocol-testing/bgp/bgp_stack/bgp_flag.ivy",
            "#lang ivy1.7\n\nrelation bgp_flag\n",
        )
        graph = _scan(root).requirement_graph

        reads = [d for s, t, d in graph.edges if t == EdgeType.READS and quic in s]
        assert reads == []

    # An orphan is the exception: it is judged against every protocol's
    # declarations, by qualified name, never against the graph's nodes.

    def test_an_orphan_is_judged_against_every_protocols_declarations(self, tmp_path):
        from ivy_lsp.lsp.viz_coverage import handle_coverage_gaps

        root = _root(tmp_path)
        graph = _bare_indexer(root).requirement_graph
        quic = str(root / "protocol-testing/quic/quic_stack/quic_mon.ivy")
        graph.add_file_requirements(
            quic, [_req(quic, 3, "only_bgp"), _req(quic, 5, "nowhere")]
        )
        bgp = str(root / "protocol-testing/bgp/bgp_stack/bgp_only.ivy")

        result = handle_coverage_gaps(
            _FakeServer(graph, root, _declaring(("only_bgp", bgp, 2))), {}
        )

        assert [o["id"] for o in result["orphanRequirements"]] == [f"{quic}:5"]

    def test_a_compile_found_action_declares_nothing(self, tmp_path):
        from ivy_lsp.lsp.viz_coverage import handle_coverage_gaps

        root = _root(tmp_path)
        graph = _graph_of(root)
        quic = str(root / "protocol-testing/quic/quic_stack/quic_mon.ivy")
        graph.add_file_requirements(quic, [_req(quic, 3, "send")])
        quic_test = str(root / "protocol-testing/quic/quic_tests/quic_test.ivy")
        enrich_requirement_graph(
            graph,
            CompiledModuleIR(
                actions={"send": ActionIR(name="send", is_exported=True)},
                success=True,
                source_file=quic_test,
            ),
        )
        other = str(root / "protocol-testing/quic/quic_stack/quic_other.ivy")

        result = handle_coverage_gaps(
            _FakeServer(graph, root, _declaring(("recv", other, 1))), {}
        )

        assert [o["id"] for o in result["orphanRequirements"]] == [f"{quic}:3"]

    def test_the_orphaned_hook_hint_is_judged_against_every_protocol(self, tmp_path):
        from ivy_lsp.core.analysis.orphan_basis import orphan_basis
        from ivy_lsp.core.coverage_hints import compute_coverage_hints

        root = _root(tmp_path)
        graph = _graph_of(root)
        quic = str(root / "protocol-testing/quic/quic_stack/quic_mon.ivy")
        graph.add_file_requirements(
            quic, [_req(quic, 3, "only_bgp"), _req(quic, 5, "nowhere")]
        )
        bgp = str(root / "protocol-testing/bgp/bgp_stack/bgp_only.ivy")
        basis = orphan_basis(_declaring(("only_bgp", bgp, 2)))

        hints = [
            h.line
            for h in compute_coverage_hints(graph, quic, basis=basis)
            if h.code == "ivy.monitor.orphanedHook"
        ]
        assert hints == [5]

    def test_code_lenses_count_the_open_documents_protocol(self, three_protocols):
        from ivy_lsp.lsp.ui.code_lens import compute_code_lenses

        _root_, paths, indexer = three_protocols
        titles = [
            lens.command.title
            for lens in compute_code_lenses(indexer, paths[QUIC], SEND)
            if lens.command is not None
        ]

        assert any(t.startswith("1 require") for t in titles), titles
        assert "read by 1 requirements across 1 files" in titles, titles

    def test_the_unmonitored_action_hint_reads_the_open_documents_protocol(
        self, tmp_path
    ):
        from ivy_lsp.lsp.diagnostics.compute import compute_requirement_diagnostics

        root = _root(tmp_path)
        quic_body = "#lang ivy1.7\n\naction poll = {}\n"
        quic = _write(root, "protocol-testing/quic/quic_stack/quic_poll.ivy", quic_body)
        _write(
            root,
            "protocol-testing/bgp/bgp_stack/bgp_poll.ivy",
            "#lang ivy1.7\n\naction poll = {}\n\nbefore poll {\n    require true\n}\n",
        )
        indexer = _scan(root)

        codes = [
            d.code for d in compute_requirement_diagnostics(quic_body, quic, indexer)
        ]
        assert "ivy.action.noMonitor" in codes

    def test_an_action_its_own_protocol_monitors_draws_no_unmonitored_hint(
        self, tmp_path
    ):
        from ivy_lsp.lsp.diagnostics.compute import compute_requirement_diagnostics

        root = _root(tmp_path)
        monitored = (
            "#lang ivy1.7\n\naction poll = {}\n\nbefore poll {\n    require true\n}\n"
        )
        bare = "#lang ivy1.7\n\naction poll = {}\n"
        quic = _write(root, "protocol-testing/quic/quic_stack/quic_poll.ivy", monitored)
        bgp = _write(root, "protocol-testing/bgp/bgp_stack/bgp_poll.ivy", bare)
        indexer = _scan(root)

        def codes(text: str, path: str) -> List[str]:
            return [
                d.code for d in compute_requirement_diagnostics(text, path, indexer)
            ]

        assert "ivy.action.noMonitor" not in codes(monitored, quic)
        assert "ivy.action.noMonitor" in codes(bare, bgp)

    def test_an_action_whose_only_monitor_is_around_draws_no_unmonitored_hint(
        self, tmp_path
    ):
        from ivy_lsp.core.coverage_hints import compute_coverage_hints
        from ivy_lsp.lsp.diagnostics.compute import (
            compute_diagnostics,
            compute_requirement_diagnostics,
        )

        root = _root(tmp_path)
        around = (
            "#lang ivy1.7\n\naction poll = {}\n\naround poll {\n"
            "    require true;\n    ...\n    ensure true\n}\n\nexport poll\n"
        )
        bare = "#lang ivy1.7\n\naction poll = {}\n\nexport poll\n"
        quic = _write(root, "protocol-testing/quic/quic_stack/quic_poll.ivy", around)
        bgp = _write(root, "protocol-testing/bgp/bgp_stack/bgp_poll.ivy", bare)
        indexer = _scan(root)

        def producers(text: str, path: str) -> List[List[Any]]:
            return [
                [d.code for d in compute_requirement_diagnostics(text, path, indexer)],
                [
                    h.code
                    for h in compute_coverage_hints(indexer.requirement_graph, path)
                ],
                [
                    d.code
                    for d in compute_diagnostics(
                        FallbackOnlyParser(), text, path, indexer
                    )
                ],
            ]

        assert all("ivy.action.noMonitor" in codes for codes in producers(bare, bgp))
        assert not any(
            "ivy.action.noMonitor" in codes for codes in producers(around, quic)
        )

    def test_completion_offers_the_open_documents_protocols_names(self, tmp_path):
        from lsprotocol import types as lsp

        from ivy_lsp.lsp.completion import compute_semantic_completions, get_completions

        root = _root(tmp_path)
        body = (
            "#lang ivy1.7\n\nrelation {p}_flag\n\naction {p}_only = {{\n"
            "    {p}_flag := true\n}}\n\nbefore {p}_only {{\n    require {p}_flag\n}}\n"
        )
        quic_text = body.format(p="quic")
        quic = _write(root, "protocol-testing/quic/quic_stack/q.ivy", quic_text)
        _write(root, "protocol-testing/bgp/bgp_stack/b.ivy", body.format(p="bgp"))
        indexer = _scan(root)
        graph = indexer.requirement_graph

        # The cursor after a new "before " line at the end of quic's file.
        lines = quic_text.split("\n") + ["before "]
        position = lsp.Position(line=len(lines) - 1, character=len("before "))
        actions = {
            item.label
            for item in get_completions(indexer, quic, position, lines, graph).items
        }
        variables = {
            item["label"]
            for item in compute_semantic_completions(graph, quic, 9, "before")
        }
        assert "quic_only" in actions and "bgp_only" not in actions
        assert "quic_flag" in variables and "bgp_flag" not in variables

    def test_suggestions_for_an_action_resolve_in_the_files_protocol(
        self, three_protocols
    ):
        from ivy_lsp.lsp.viz_suggestions import handle_smart_suggestions

        root, paths, indexer = three_protocols
        result = handle_smart_suggestions(
            _FakeServer(indexer.requirement_graph, root),
            {"actionName": "send", "filePath": paths[QUIC]},
        )

        guards = [
            (s["name"], s["file"], s.get("protocol"))
            for s in result["suggestions"]
            if s["type"] == "missing_guard"
        ]
        assert guards == [("counter", paths[QUIC], "quic")]

    def test_a_scoped_view_still_classifies_directions(self, tmp_path):
        from ivy_lsp.lsp.visualization import (
            handle_action_requirements,
            handle_model_summary_table,
        )

        # One protocol only, so today's graph files the node in quic too: a
        # guard on both sides, red only when a node id reaches the scope.
        root = _root(tmp_path)
        quic = _write(root, QUIC)
        graph = _scan(root).requirement_graph
        graph.register_test_scope(
            TestScope(
                test_file=quic,
                include_closure=frozenset({quic}),
                exported_actions=frozenset({"send"}),
                imported_actions=frozenset(),
                tester_role="unknown",
                kind="entry_point",
            )
        )
        server = _FakeServer(graph, root)
        params = {"testFile": quic}

        actions = handle_action_requirements(server, params)["actions"]
        rows = handle_model_summary_table(server, params)["rows"]
        for entries, key in ((actions, "actionName"), (rows, "actionName")):
            directions = {e[key]: e["direction"] for e in entries}
            assert directions["send"] == "GENERATED"


# ---------------------------------------------------------------------------
# R5: every reply entry for an action or a state variable names its protocol
# ---------------------------------------------------------------------------


def _mcp(graph: Any, root: Path) -> Any:
    from ivy_lsp.mcp.startup import start_mcp

    return start_mcp(
        workspace_root=str(root), requirement_graph=graph, _return_app=True
    )


def _text(result: Any) -> str:
    if isinstance(result, tuple):
        if len(result) > 1 and isinstance(result[1], dict) and "result" in result[1]:
            return result[1]["result"]
        result = result[0]
    return "\n".join(block.text for block in result if hasattr(block, "text"))


async def _call(graph: Any, root: Path, tool: str, args: dict) -> dict:
    return json.loads(_text(await _mcp(graph, root).call_tool(tool, args)))


def _own_protocol(entry: dict, root: Path) -> str:
    """The protocol directory an entry's own file sits under."""
    # The summary's rows name a file under the root relative to it.
    file = os.path.join(root, entry["file"])
    rel = os.path.relpath(file, root).split(os.sep)
    return rel[1] if rel[0] == "protocol-testing" else ""


@pytest.mark.unit
class TestEveryReplyEntryNamesItsProtocol:
    @pytest.mark.asyncio
    async def test_the_requirements_view(self, three_protocols):
        root, _paths, indexer = three_protocols
        data = await _call(
            indexer.requirement_graph, root, "ivy_visualize", {"mode": "requirements"}
        )

        sends = [a for a in data["actions"] if a["actionName"] == "send"]
        assert sorted(str(a.get("protocol")) for a in sends) == ["apt", "bgp", "quic"]
        for action in data["actions"]:
            assert action.get("protocol") == _own_protocol(action, root)
            assert "/" not in action["qualifiedName"]
            for key in ("stateVarsRead", "stateVarsWritten"):
                for state_var in action[key]:
                    assert state_var.get("protocol") == action.get("protocol")

    @pytest.mark.asyncio
    async def test_the_summary_rows(self, three_protocols):
        root, _paths, indexer = three_protocols
        data = await _call(
            indexer.requirement_graph, root, "ivy_visualize", {"mode": "summary"}
        )

        assert data["rows"]
        for row in data["rows"]:
            assert row.get("protocol") == _own_protocol(row, root)

    @pytest.mark.asyncio
    async def test_the_suggestions(self, three_protocols):
        root, _paths, indexer = three_protocols
        data = await _call(
            indexer.requirement_graph,
            root,
            "ivy_quality",
            {"mode": "suggestions", "relative_path": QUIC, "max_items": 0},
        )

        filed = [s for s in data["suggestions"] if s.get("file")]
        assert filed
        assert {s.get("protocol") for s in filed} == {"quic"}

    @pytest.mark.asyncio
    async def test_the_dependencies_view(self, three_protocols):
        root, _paths, indexer = three_protocols
        data = await _call(
            indexer.requirement_graph,
            root,
            "ivy_visualize",
            {"mode": "dependencies", "include_state_vars": True},
        )

        kinds = {n["type"] for n in data["nodes"]}
        assert {"action", "stateVar"} <= kinds
        for node in data["nodes"]:
            if node["file"]:
                assert node.get("protocol") == _own_protocol(node, root)
            assert node["id"] == f"{node.get('protocol')}/{node['label']}"

    @pytest.mark.asyncio
    async def test_the_state_machine_view(self, three_protocols):
        root, _paths, indexer = three_protocols
        data = await _call(
            indexer.requirement_graph, root, "ivy_visualize", {"mode": "state_machine"}
        )

        states = [n for n in data["nodes"] if n["type"] == "state"]
        assert states
        for node in states:
            assert node["id"] == f"{node.get('protocol')}/{node['label']}"

    def test_the_unguarded_state_variables(self, three_protocols):
        from ivy_lsp.lsp.viz_coverage import handle_coverage_gaps

        root, paths, indexer = three_protocols
        result = handle_coverage_gaps(_FakeServer(indexer.requirement_graph, root), {})

        counters = [
            (str(v.get("protocol")), v["file"])
            for v in result["unguardedStateVars"]
            if v["name"] == "counter"
        ]
        expected = [
            (proto, paths[rel])
            for proto, rel in (("quic", QUIC), ("bgp", BGP), ("apt", SYSTEM_MODEL))
        ]
        assert sorted(counters) == sorted(expected)
