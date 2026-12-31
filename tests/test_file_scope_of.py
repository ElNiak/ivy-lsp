"""The File scope an index build wires its calls with (engine-landing 393).

``file_scope_of`` gives each file what ``get_scope_files_for_file`` gives it: the
union of the include closures of every test scope holding the file, or, for a file
no scope holds, the file and its transitive includes. The build's paths are relative
to the protocol directory; the scope's are absolute and normalized.
"""

from __future__ import annotations

import gzip
import os
import pickle
from pathlib import Path
from types import SimpleNamespace

import ivy.ivy_ast  # noqa: F401
import pytest

from ivy_lsp.core.indexer.include_resolver import IncludeResolver
from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer
from ivy_lsp.core.parsing.fallback_parser import FallbackOnlyParser
from ivy_lsp.core.parsing.symbols import IncludeGraph
from ivy_lsp.core.parsing.tiered_extractor import tier1_available
from ivy_lsp.core.semantic.edges import SemanticEdgeType
from ivy_lsp.core.semantic.nodes import SymbolNode
from ivy_lsp.core.workspace.context import WorkspaceContext
from ivy_lsp.core.workspace.detection import WorkspaceConfig
from ivy_lsp.infra.config import reset_config
from ivy_lsp.lsp.index_builder import IndexBuilder, file_scope_of
from ivy_lsp.lsp.offline_index_loader import populate_from_offline_index
from ivy_lsp.mcp.model_builder import merge_stored_requirement_graphs

pytestmark = [pytest.mark.unit]

P = "/w/protocol-testing/p"


@pytest.fixture(autouse=True)
def _fresh_config():
    reset_config()
    yield
    reset_config()


def _scope(*rel_paths: str) -> SimpleNamespace:
    return SimpleNamespace(include_closure=frozenset(rel_paths))


def _graph(edges) -> IncludeGraph:
    graph = IncludeGraph()
    for src, dst in edges:
        graph.add_edge(src, dst)
    return graph


def _abs(*rel_paths: str) -> frozenset:
    return frozenset(os.path.normpath(os.path.join(P, r)) for r in rel_paths)


TWO_TESTS = [
    _scope("p_tests/t1.ivy", "p_stack/shared.ivy", "p_stack/a.ivy"),
    _scope("p_tests/t2.ivy", "p_stack/shared.ivy", "p_stack/b.ivy"),
]


class TestFileScopeOf:
    def test_a_file_in_two_test_closures_sees_both(self):
        scope_of = file_scope_of(TWO_TESTS, IncludeGraph(), P)
        assert scope_of(f"{P}/p_stack/shared.ivy") == _abs(
            "p_tests/t1.ivy",
            "p_tests/t2.ivy",
            "p_stack/shared.ivy",
            "p_stack/a.ivy",
            "p_stack/b.ivy",
        )

    def test_a_file_in_one_test_closure_sees_that_one(self):
        scope_of = file_scope_of(TWO_TESTS, IncludeGraph(), P)
        assert scope_of(f"{P}/p_stack/a.ivy") == _abs(
            "p_tests/t1.ivy", "p_stack/shared.ivy", "p_stack/a.ivy"
        )

    def test_an_orphan_file_sees_itself_and_its_transitive_includes(self):
        graph = _graph(
            [
                ("p_stack/orphan.ivy", "p_stack/x.ivy"),
                ("p_stack/x.ivy", "p_stack/y.ivy"),
                ("p_stack/z.ivy", "p_stack/a.ivy"),
            ]
        )
        scope_of = file_scope_of(TWO_TESTS, graph, P)
        assert scope_of(f"{P}/p_stack/orphan.ivy") == _abs(
            "p_stack/orphan.ivy", "p_stack/x.ivy", "p_stack/y.ivy"
        )

    def test_an_orphan_with_no_includes_sees_itself(self):
        scope_of = file_scope_of(TWO_TESTS, IncludeGraph(), P)
        assert scope_of(f"{P}/p_stack/alone.ivy") == _abs("p_stack/alone.ivy")

    def test_a_foreign_path_is_the_sibling_protocols_file(self):
        foreign = "../q/q_stack/q_types.ivy"
        scopes = [_scope("p_tests/t1.ivy", "p_stack/a.ivy", foreign)]
        graph = _graph([("p_stack/orphan.ivy", foreign)])
        scope_of = file_scope_of(scopes, graph, P)
        sibling = "/w/protocol-testing/q/q_stack/q_types.ivy"
        assert sibling in scope_of(f"{P}/p_stack/a.ivy")
        assert scope_of(sibling) == scope_of(f"{P}/p_stack/a.ivy")
        assert scope_of(f"{P}/p_stack/orphan.ivy") == {
            f"{P}/p_stack/orphan.ivy",
            sibling,
        }

    def test_the_argument_is_normalized(self):
        scope_of = file_scope_of(TWO_TESTS, IncludeGraph(), P + "/")
        assert scope_of(f"{P}/p_tests/../p_stack/./shared.ivy") == scope_of(
            f"{P}/p_stack/shared.ivy"
        )

    def test_the_scopes_are_read_in_one_pass(self):
        scope_of = file_scope_of(iter(TWO_TESTS), IncludeGraph(), P)
        assert len(scope_of(f"{P}/p_stack/shared.ivy")) == 5
        assert len(scope_of(f"{P}/p_stack/b.ivy")) == 3


TYPES = "#lang ivy1.7\n\ntype cid\n"
GO = "#lang ivy1.7\n\ninclude types\n\naction go(c:cid) = {\n    call bar(c)\n}\n"
BAR = "#lang ivy1.7\n\ninclude types\n\naction bar(c:cid)\n"
SOLO = (
    "#lang ivy1.7\n\ninclude types\ninclude a1\n\n"
    "action solo(c:cid) = {\n    call bar(c)\n}\n"
)


def _built_protocol(root: Path) -> Path:
    """Write protocol ``p`` under *root*, build its index, and return its folder.

    Two tests hold ``shared.ivy``, each with one holder of ``bar``;
    ``outside.ivy`` and ``orphan.ivy`` are held by none.
    """
    proto = root / "protocol-testing" / "p"
    (proto / "p_stack").mkdir(parents=True)
    (proto / "p_tests").mkdir()
    stack = {
        "types.ivy": TYPES,
        "shared.ivy": GO,
        "a1.ivy": BAR,
        "a2.ivy": BAR,
        "outside.ivy": BAR,
        "orphan.ivy": SOLO,
    }
    for name, text in stack.items():
        (proto / "p_stack" / name).write_text(text)
    for test, holder in (("one", "a1"), ("two", "a2")):
        (proto / "p_tests" / f"p_{test}_test.ivy").write_text(
            f"#lang ivy1.7\n\ninclude shared\ninclude {holder}\n\nexport go\n"
        )
    config = WorkspaceConfig(workspace_root=str(root), detected_by="test")
    summary = IndexBuilder(str(root), config).build_protocol(str(proto))
    assert summary["status"] == "ok", summary
    return proto


class TestTheIndexBuild:
    def test_a_shared_file_sees_every_test_holding_it_and_an_orphan_its_includes(
        self, tmp_path
    ):
        proto = _built_protocol(tmp_path)
        with gzip.open(
            str(proto / ".ivy-index" / "semantic_model.pickle.gz"), "rb"
        ) as fh:
            model = pickle.load(fh)
        calls = {
            (node.qualified_name, os.path.basename(model.get_node(target).file))
            for node in model.get_nodes_by_type(SymbolNode)
            for etype, target in model.get_outgoing(node.id)
            if etype == SemanticEdgeType.CALLS
        }
        assert calls == {("go", "a1.ivy"), ("go", "a2.ivy"), ("solo", "a1.ivy")}

    def test_each_files_scope_is_the_one_the_server_gives(self, tmp_path):
        # The build's stored scopes and include graph, read by file_scope_of and
        # by the server's get_scope_files_for_file after its own offline load.
        root = tmp_path.resolve()
        proto = _built_protocol(root)
        config = WorkspaceConfig(workspace_root=str(root), detected_by="test")
        context = WorkspaceContext(str(root), "fallback", config)
        context.load_indexes()
        stored = context.protocol_indexes["p"]
        # Read before the merge remaps the stored graph's paths in place.
        scope_of = file_scope_of(
            [scope for _, scope in stored.requirement_graph.iter_test_scopes()],
            stored.includes,
            str(proto),
        )
        merge = merge_stored_requirement_graphs(
            context.protocol_indexes, str(root), tier1_available
        )
        assert merge.graph is not None, merge.skipped
        indexer = WorkspaceIndexer(
            str(root), FallbackOnlyParser(), IncludeResolver(str(root))
        )
        populate_from_offline_index(context, indexer, requirement_graph=merge.graph)

        files = sorted(str(f) for f in proto.glob("p_*/*.ivy"))
        assert len(files) == 8
        held = {bool(indexer.requirement_graph.get_tests_for_file(f)) for f in files}
        assert held == {True, False}
        for f in files:
            assert scope_of(f) == indexer.get_scope_files_for_file(f), f
