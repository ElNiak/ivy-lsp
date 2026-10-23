"""Every indexed protocol must reach the workspace requirement graph.

The offline route used to return the first acceptable protocol's graph as if
it were the whole workspace's. With seven indexed protocols that made six of
them invisible, and an invisible requirement answers "absent" exactly as a
genuinely missing one does. Nothing caught it because no test used more than
one protocol.
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

from ivy_lsp.core.analysis.requirement_graph import (
    EdgeType,
    RequirementGraph,
    RequirementNode,
)
from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel, TestScope
from ivy_lsp.lsp.index_builder import INDEX_FORMAT_VERSION

pytestmark = pytest.mark.unit

ACCEPTABLE_MANIFEST = {
    "version": INDEX_FORMAT_VERSION,
    "default_parse_tier": "ast",
    "tier1_available": True,
}


LIVE_SOURCE = """#lang ivy1.7

type t
interpret t -> int

export action send(x:t) = {
    require x > 0;
}
"""


def _requirement(req_id: str, file: str, line: int = 10) -> RequirementNode:
    return RequirementNode(
        id=req_id,
        kind="require",
        formula_text="x > 0",
        line=line,
        col=0,
        file=file,
        monitor_action="send",
        mixin_kind="before",
        extraction_tier="ast",
    )


# --- the merge primitive ----------------------------------------------------


def test_merge_from_brings_nodes_from_both_graphs():
    a = RequirementGraph()
    a.add_requirement(_requirement("a.ivy:1", "a.ivy", 1))
    b = RequirementGraph()
    b.add_requirement(_requirement("b.ivy:2", "b.ivy", 2))

    a.merge_from(b)

    assert set(a.requirements) == {"a.ivy:1", "b.ivy:2"}


def test_merge_from_deduplicates_edges_and_stays_idempotent():
    a = RequirementGraph()
    a.add_requirement(_requirement("a.ivy:1", "a.ivy", 1))
    b = RequirementGraph()
    b.add_requirement(_requirement("b.ivy:2", "b.ivy", 2))
    b.add_edge("b.ivy:2", EdgeType.READS, "var")

    a.merge_from(b)
    a.merge_from(b)

    assert a.edges.count(("b.ivy:2", EdgeType.READS, "var")) == 1
    assert a.get_outgoing_edges("b.ivy:2") == [(EdgeType.READS, "var")]


def test_merge_from_carries_the_test_scope_layer():
    """A plain base-class merge would silently drop every scope but the first."""
    a = ScopedRequirementModel()
    b = ScopedRequirementModel()
    b._test_scopes["quic_tests/quic_test.ivy"] = TestScope(
        test_file="quic_tests/quic_test.ivy",
        include_closure=frozenset(),
        exported_actions=frozenset(),
        imported_actions=frozenset(),
        tester_role="client",
        kind="entry_point",
    )

    a.merge_from(b)

    assert a.has_test_scope("quic_tests/quic_test.ivy")


def test_merge_from_tolerates_a_graph_with_no_scope_layer():
    scoped = ScopedRequirementModel()
    plain = RequirementGraph()
    plain.add_requirement(_requirement("p.ivy:1", "p.ivy", 1))

    scoped.merge_from(plain)

    assert "p.ivy:1" in scoped.requirements
    assert scoped.list_test_files() == []


# --- the offline route ------------------------------------------------------


def _protocol(tmp_path, name, req_file, staleness="fresh"):
    """One fake ProtocolIndex whose graph holds a single requirement."""
    proto_dir = tmp_path / "protocol-testing" / name
    proto_dir.mkdir(parents=True)
    graph = ScopedRequirementModel()
    graph.add_requirement(_requirement(f"{req_file}:10", req_file))
    return proto_dir, SimpleNamespace(
        manifest=dict(ACCEPTABLE_MANIFEST),
        requirement_graph=graph,
        index_dir=str(proto_dir / ".ivy-index"),
        staleness=SimpleNamespace(status=staleness),
    )


def test_offline_route_merges_every_protocol(tmp_path, monkeypatch):
    """The regression test for first-wins: both protocols must survive."""
    from ivy_lsp.mcp import model_builder

    monkeypatch.setattr(model_builder, "tier1_available", lambda: True)
    dir_one, one = _protocol(tmp_path, "one", "one.ivy")
    dir_two, two = _protocol(tmp_path, "two", "two.ivy")
    ctx = SimpleNamespace(
        has_index=lambda: True,
        protocol_indexes={"one": one, "two": two},
    )

    graph = model_builder.build_requirement_graph(
        root=str(tmp_path),
        ivy_files=[],
        resolver=None,
        include_paths=[],
        exclude_dirs=frozenset(),
        workspace_context=ctx,
    )

    assert graph is not None
    files = {req.file for req in graph.requirements.values()}
    assert files == {
        os.path.join(str(dir_one), "one.ivy"),
        os.path.join(str(dir_two), "two.ivy"),
    }


def test_offline_route_refuses_a_partial_merge(tmp_path, monkeypatch):
    """One unusable protocol must not yield a graph missing it silently.

    Falling through to the live build is slower but honest; returning the
    other protocols would be indistinguishable from those requirements not
    existing.
    """
    from ivy_lsp.mcp import model_builder

    monkeypatch.setattr(model_builder, "tier1_available", lambda: True)
    _, good = _protocol(tmp_path, "good", "good.ivy")
    _, stale = _protocol(tmp_path, "stale", "stale.ivy", staleness="stale_major")
    ctx = SimpleNamespace(
        has_index=lambda: True,
        protocol_indexes={"good": good, "stale": stale},
    )
    # A real source file, so the fallback produces a graph of its own rather
    # than the empty None an absent file list would give.
    (tmp_path / "live.ivy").write_text(LIVE_SOURCE)

    graph = model_builder.build_requirement_graph(
        root=str(tmp_path),
        ivy_files=["live.ivy"],
        resolver=None,
        include_paths=[],
        exclude_dirs=frozenset(),
        workspace_context=ctx,
    )

    assert graph is not None
    basenames = {os.path.basename(r.file) for r in graph.requirements.values()}
    assert basenames == {"live.ivy"}, "the cached partial must not be served"
