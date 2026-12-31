"""Tests for the include cascade of the incremental T1/T2 pass and its budget."""

from ivy_lsp.core.parsing.symbols import IncludeGraph
from ivy_lsp.lsp.bulk_orchestrator import expand_with_budget


def test_expand_with_budget_leaves_a_file_with_no_includer_alone():
    """What a dirty file includes is not dirty."""
    graph = IncludeGraph()
    graph.add_edge("conn.ivy", "types.ivy")
    assert expand_with_budget({"conn.ivy"}, graph, 10) == {"conn.ivy"}


def test_expand_with_budget_follows_the_includers_of_includers():
    """Changing types.ivy cascades to conn.ivy and test.ivy."""
    graph = IncludeGraph()
    graph.add_edge("conn.ivy", "types.ivy")
    graph.add_edge("test.ivy", "conn.ivy")
    assert expand_with_budget({"types.ivy"}, graph, 10) == {
        "types.ivy",
        "conn.ivy",
        "test.ivy",
    }


def test_expand_with_budget_under_budget():
    """When cascade is under budget, returns expanded set."""
    graph = IncludeGraph()
    graph.add_edge("conn.ivy", "types.ivy")
    dirty = {"types.ivy"}
    result = expand_with_budget(dirty, graph, 10, budget_ratio=0.5)
    assert result is not None
    assert result == {"types.ivy", "conn.ivy"}


def test_expand_with_budget_exceeded():
    """When cascade exceeds 50%, returns None to signal fallback."""
    graph = IncludeGraph()
    for i in range(9):
        graph.add_edge(f"f{i}.ivy", f"f{i+1}.ivy")
    dirty = {"f9.ivy"}
    total_files = 10
    result = expand_with_budget(dirty, graph, total_files, budget_ratio=0.5)
    assert result is None
