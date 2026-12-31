"""Tests for IncludeGraph serialization (to_edges / from_edges)."""

from ivy_lsp.core.parsing.symbols import IncludeGraph


class TestIncludeGraphSerialization:
    def test_to_edges_simple(self):
        graph = IncludeGraph()
        graph.add_edge("a.ivy", "b.ivy")
        graph.add_edge("a.ivy", "c.ivy")
        edges = graph.to_edges()
        assert edges == {"a.ivy": ["b.ivy", "c.ivy"]}

    def test_to_edges_empty(self):
        graph = IncludeGraph()
        assert graph.to_edges() == {}

    def test_to_edges_values_sorted(self):
        graph = IncludeGraph()
        graph.add_edge("x.ivy", "z.ivy")
        graph.add_edge("x.ivy", "a.ivy")
        graph.add_edge("x.ivy", "m.ivy")
        edges = graph.to_edges()
        assert edges["x.ivy"] == ["a.ivy", "m.ivy", "z.ivy"]

    def test_from_edges_simple(self):
        data = {"a.ivy": ["b.ivy", "c.ivy"]}
        graph = IncludeGraph.from_edges(data)
        assert set(graph.to_edges().get("a.ivy", [])) == {"b.ivy", "c.ivy"}
        assert graph.get_included_by("b.ivy") == {"a.ivy"}
        assert graph.get_included_by("c.ivy") == {"a.ivy"}

    def test_from_edges_empty(self):
        graph = IncludeGraph.from_edges({})
        assert graph.to_edges() == {}

    def test_roundtrip(self):
        graph = IncludeGraph()
        graph.add_edge("a.ivy", "b.ivy")
        graph.add_edge("a.ivy", "c.ivy")
        graph.add_edge("b.ivy", "d.ivy")

        restored = IncludeGraph.from_edges(graph.to_edges())

        assert set(restored.to_edges().get("a.ivy", [])) == set(
            graph.to_edges().get("a.ivy", [])
        )
        assert set(restored.to_edges().get("b.ivy", [])) == set(
            graph.to_edges().get("b.ivy", [])
        )
        assert restored.get_included_by("d.ivy") == graph.get_included_by("d.ivy")

    def test_roundtrip_preserves_transitive(self):
        graph = IncludeGraph()
        graph.add_edge("a.ivy", "b.ivy")
        graph.add_edge("b.ivy", "c.ivy")
        graph.add_edge("c.ivy", "d.ivy")

        restored = IncludeGraph.from_edges(graph.to_edges())
        assert restored.get_transitive_includes("a.ivy") == {"b.ivy", "c.ivy", "d.ivy"}

    def test_roundtrip_multiple_roots(self):
        graph = IncludeGraph()
        graph.add_edge("test1.ivy", "shared.ivy")
        graph.add_edge("test2.ivy", "shared.ivy")
        graph.add_edge("shared.ivy", "types.ivy")

        restored = IncludeGraph.from_edges(graph.to_edges())

        assert set(restored.to_edges().get("test1.ivy", [])) == {"shared.ivy"}
        assert set(restored.to_edges().get("test2.ivy", [])) == {"shared.ivy"}
        assert restored.get_included_by("shared.ivy") == {"test1.ivy", "test2.ivy"}
        assert restored.get_transitive_includes("test1.ivy") == {
            "shared.ivy",
            "types.ivy",
        }


def test_get_transitive_included_by_empty():
    """No reverse dependents for an unknown file."""
    graph = IncludeGraph()
    assert graph.get_transitive_included_by("unknown.ivy") == set()


def test_get_transitive_included_by_single_hop():
    """Direct includers are returned."""
    graph = IncludeGraph()
    graph.add_edge("conn.ivy", "types.ivy")
    graph.add_edge("frame.ivy", "types.ivy")
    result = graph.get_transitive_included_by("types.ivy")
    assert result == {"conn.ivy", "frame.ivy"}


def test_get_transitive_included_by_transitive():
    """Transitive includers are returned: test includes conn includes types."""
    graph = IncludeGraph()
    graph.add_edge("conn.ivy", "types.ivy")
    graph.add_edge("test.ivy", "conn.ivy")
    result = graph.get_transitive_included_by("types.ivy")
    assert result == {"conn.ivy", "test.ivy"}


def test_get_transitive_included_by_cycle_safety():
    """Cycles in the include graph don't cause infinite loops."""
    graph = IncludeGraph()
    graph.add_edge("a.ivy", "b.ivy")
    graph.add_edge("b.ivy", "c.ivy")
    graph.add_edge("c.ivy", "a.ivy")
    result = graph.get_transitive_included_by("b.ivy")
    assert result == {"a.ivy", "c.ivy"}


def test_get_transitive_included_by_excludes_self():
    """The starting file is not included in the result."""
    graph = IncludeGraph()
    graph.add_edge("conn.ivy", "types.ivy")
    result = graph.get_transitive_included_by("types.ivy")
    assert "types.ivy" not in result
