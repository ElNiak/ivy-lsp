"""The requirement graph's actions are declared actions and monitors' targets.

A ``Function``-kind symbol (a relation, function, definition or derived) never
makes an action node, nor does a mixer action, the ``ActionDecl`` Ivy's parser
makes of every monitor and ``implement`` block and names ``<target>[afterN]``. A
monitor's or an ``implement`` block's own symbol places its target's node only when
no declaration of the target is among the protocol's symbols. The
``ivy.action.noMonitor`` hint carries the action's name in its ``data``, and the
quick fix inserts that name.

Each fixture is read on both parse tiers, Ivy's parser and the lexer scan, through
the Language Server's publish (``compute_diagnostics``) and through the MCP tool's
coverage layer. Each fixture has a workspace of its own, so that no two share an
action's node.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List

import pytest

from ivy_lsp.core.indexer.include_resolver import IncludeResolver
from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer
from ivy_lsp.core.parsing.fallback_parser import FallbackOnlyParser

STACK = "protocol-testing/bgp/bgp_stack"
NO_MONITOR = "ivy.action.noMonitor"

# The tiers a file's symbols can come from: Ivy's parser, or the lexer scan.
TIERS = ["parser", "lexer"]

# A monitor whose requirement constrains its target.
MONITORED = """#lang ivy1.7

type t

action a(x:t) = {}

after a {
    require x = x
}
"""

# A monitor that holds no requirement, after a one-line declaration.
UNCONSTRAINED = """#lang ivy1.7

type t

action a(x:t)

after a {
}
"""

# State and a pure definition beside one action.
STATE = """#lang ivy1.7

type t

relation r(X:t)
function f(X:t) : t
definition d(X:t) = X

action b(x:t) = {}
"""

# A monitor in a file that sorts before its target's declaration file.
EARLY_MONITOR = """#lang ivy1.7

include b_decl

after a {
}
"""
LATE_DECLARATION = """#lang ivy1.7

type t

action a(x:t)
"""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _parser(tier: str) -> Any:
    if tier == "parser":
        pytest.importorskip("ivy")
        from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

        return IvyParserWrapper()
    return FallbackOnlyParser()


def _root(tmp_path: Path) -> Path:
    return Path(os.path.realpath(tmp_path)) / "ws"


def _workspace(tmp_path: Path, files: Dict[str, str]) -> Dict[str, str]:
    """Write *files* under one protocol's stack and return name -> real path."""
    stack = _root(tmp_path) / STACK
    stack.mkdir(parents=True)
    paths = {}
    for name, body in files.items():
        (stack / name).write_text(body)
        paths[name] = str(stack / name)
    return paths


def _scan(tmp_path: Path, tier: str, paths: Dict[str, str]) -> WorkspaceIndexer:
    """The Language Server's scan, then a re-index of each file as a save does.

    The scan reads every file with the lexer; a re-index reads it with the
    indexer's parser, so the parser tier's symbols replace the scan's. The
    parser arm first checks that Ivy's parser takes every file, so it cannot
    pass on the lexer's symbols.
    """
    root = _root(tmp_path)
    std = root.parent / "std"
    std.mkdir(exist_ok=True)
    parser = _parser(tier)
    resolver = IncludeResolver(str(root), ivy_include_path=str(std))
    indexer = WorkspaceIndexer(str(root), parser, resolver)
    indexer.index_workspace()
    if tier == "parser":
        for path in sorted(paths.values()):
            assert parser.parse(Path(path).read_text(), path).success, path
            indexer.reindex_own_file(path, indexer.next_reindex_generation(path))
    return indexer


def _published_lines(indexer: WorkspaceIndexer, tier: str, path: str) -> List[int]:
    """The 0-based lines of the noMonitor hints the Language Server publishes."""
    from ivy_lsp.lsp.diagnostics.compute import compute_diagnostics

    diags = compute_diagnostics(_parser(tier), Path(path).read_text(), path, indexer)
    return sorted(d.range.start.line for d in diags if d.code == NO_MONITOR)


def _text(result: Any) -> str:
    if isinstance(result, tuple):
        if len(result) > 1 and isinstance(result[1], dict) and "result" in result[1]:
            return result[1]["result"]
        result = result[0]
    return "\n".join(block.text for block in result if hasattr(block, "text"))


async def _coverage_lines(indexer: WorkspaceIndexer, path: str) -> List[int]:
    """The 1-based lines of the noMonitor rows of the MCP tool's coverage layer."""
    from ivy_lsp.mcp.startup import start_mcp

    root = Path(path).parents[len(Path(STACK).parts)]
    app = start_mcp(
        workspace_root=str(root),
        requirement_graph=indexer.requirement_graph,
        _return_app=True,
    )
    rel = os.path.relpath(path, root / "protocol-testing")
    reply = json.loads(
        _text(
            await app.call_tool(
                "ivy_diagnostics", {"relative_path": rel, "layers": ["coverage"]}
            )
        )
    )
    return sorted(d["line"] for d in reply["diagnostics"] if d["code"] == NO_MONITOR)


def _mixer_actions(indexer: WorkspaceIndexer) -> List[str]:
    """The symbols Ivy's parser makes of monitors, named ``<target>[afterN]``."""
    return [s.name for s in indexer._symbol_table.all_symbols() if s.name.endswith("]")]


# ---------------------------------------------------------------------------
# The four fixtures
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("tier", TIERS)
class TestTheGraphsActionsAreDeclaredActionsAndMonitorsTargets:
    async def test_a_monitor_whose_requirement_constrains_its_target_draws_no_hint(
        self, tmp_path, tier
    ):
        paths = _workspace(tmp_path, {"bgp_mon.ivy": MONITORED})
        path = paths["bgp_mon.ivy"]
        indexer = _scan(tmp_path, tier, paths)
        graph = indexer.requirement_graph

        if tier == "parser":
            assert _mixer_actions(indexer), "Ivy's parser makes a mixer action"
        assert graph.get_requirements_for_action(graph.node_id_for(path, "a"))
        assert _published_lines(indexer, tier, path) == []
        assert await _coverage_lines(indexer, path) == []

    async def test_an_unconstrained_monitor_is_hinted_once_on_its_targets_declaration(
        self, tmp_path, tier
    ):
        paths = _workspace(tmp_path, {"bgp_mon.ivy": UNCONSTRAINED})
        path = paths["bgp_mon.ivy"]
        indexer = _scan(tmp_path, tier, paths)

        if tier == "parser":
            assert _mixer_actions(indexer), "Ivy's parser makes a mixer action"
        # The declaration is on line 4 (0-based), the monitor on line 6.
        assert _published_lines(indexer, tier, path) == [4]
        assert await _coverage_lines(indexer, path) == [5]

    async def test_a_relation_a_function_and_a_definition_draw_no_hint(
        self, tmp_path, tier
    ):
        paths = _workspace(tmp_path, {"bgp_state.ivy": STATE})
        path = paths["bgp_state.ivy"]
        indexer = _scan(tmp_path, tier, paths)

        # Only the action b, on line 8 (0-based), is hinted: a positive control.
        assert _published_lines(indexer, tier, path) == [8]
        assert await _coverage_lines(indexer, path) == [9]

    async def test_a_monitor_in_an_earlier_file_leaves_its_target_at_its_declaration(
        self, tmp_path, tier
    ):
        paths = _workspace(
            tmp_path,
            {"a_mon.ivy": EARLY_MONITOR, "b_decl.ivy": LATE_DECLARATION},
        )
        monitor, declaration = paths["a_mon.ivy"], paths["b_decl.ivy"]
        indexer = _scan(tmp_path, tier, paths)
        graph = indexer.requirement_graph

        node = graph.actions[graph.node_id_for(declaration, "a")]
        assert (node.file, node.line) == (declaration, 4)
        assert _published_lines(indexer, tier, monitor) == []
        assert _published_lines(indexer, tier, declaration) == [4]
        assert await _coverage_lines(indexer, monitor) == []
        assert await _coverage_lines(indexer, declaration) == [5]


# ---------------------------------------------------------------------------
# The hint carries the name its quick fix inserts
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestTheHintCarriesTheActionsName:
    def test_the_coverage_hint_names_a_dotted_action_whole(self, tmp_path):
        from ivy_lsp.core.analysis.requirement_graph import ActionNode, RequirementGraph
        from ivy_lsp.core.coverage_hints import compute_coverage_hints

        path = _workspace(tmp_path, {"bgp_frame.ivy": "#lang ivy1.7\n"})[
            "bgp_frame.ivy"
        ]
        graph = RequirementGraph()
        graph.add_action(
            ActionNode(
                id=graph.node_id_for(path, "frame.ack.handle"),
                name="handle",
                qualified_name="frame.ack.handle",
                file=path,
                line=3,
                protocol=graph.protocol_of(path),
            )
        )

        (hint,) = [
            h for h in compute_coverage_hints(graph, path) if h.code == NO_MONITOR
        ]
        assert hint.to_lsp().data == {"action": "frame.ack.handle"}
        assert hint.suggested_fix.startswith("after frame.ack.handle {")
        assert "data" not in hint.to_mcp_dict()

    @pytest.mark.parametrize("tier", TIERS)
    def test_the_graph_driven_hint_names_its_action(self, tmp_path, tier):
        from ivy_lsp.lsp.diagnostics.compute import compute_requirement_diagnostics

        paths = _workspace(tmp_path, {"bgp_mon.ivy": UNCONSTRAINED})
        path = paths["bgp_mon.ivy"]
        indexer = _scan(tmp_path, tier, paths)

        (diag,) = [
            d
            for d in compute_requirement_diagnostics(
                Path(path).read_text(), path, indexer
            )
            if d.code == NO_MONITOR
        ]
        assert diag.to_lsp().data == {"action": "a"}

    def test_the_graph_driven_hint_under_an_active_test_names_its_action(
        self, tmp_path
    ):
        from unittest.mock import MagicMock

        from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel, TestScope
        from ivy_lsp.lsp.diagnostics.compute import compute_requirement_diagnostics

        source = "#lang ivy1.7\n\naction quic.send(x:t)\n"
        paths = _workspace(
            tmp_path, {"bgp_send.ivy": source, "bgp_test.ivy": "#lang ivy1.7\n"}
        )
        path, test = paths["bgp_send.ivy"], paths["bgp_test.ivy"]
        model = ScopedRequirementModel()
        model.register_test_scope(
            TestScope(
                test_file=test,
                include_closure=frozenset({test, path}),
                exported_actions=frozenset({"quic.send"}),
                imported_actions=frozenset(),
                tester_role="client",
                kind="entry_point",
            )
        )
        model.set_active_test(test)
        indexer = MagicMock(requirement_graph=model, include_graph=None)

        (diag,) = [
            d
            for d in compute_requirement_diagnostics(source, path, indexer)
            if d.code == NO_MONITOR
        ]
        assert "active test scope" in diag.message
        assert diag.to_lsp().data == {"action": "quic.send"}

    def test_the_regex_fallback_names_its_exported_action(self, tmp_path):
        from ivy_lsp.lsp.diagnostics.compute import compute_diagnostics

        source = "#lang ivy1.7\n\naction b = {}\n\nexport b\n"
        path = _workspace(tmp_path, {"bgp_export.ivy": source})["bgp_export.ivy"]

        (diag,) = [
            d
            for d in compute_diagnostics(FallbackOnlyParser(), source, path)
            if d.code == NO_MONITOR
        ]
        assert diag.data == {"action": "b"}
