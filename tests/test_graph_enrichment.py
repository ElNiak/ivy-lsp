"""Tests for graph enrichment from CompiledModuleIR."""

from __future__ import annotations

from ivy_lsp.core.compilation.ir import ActionIR, CompiledModuleIR


class TestEnrichRequirementGraph:
    def test_adds_action_nodes_from_ir(self):
        from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel
        from ivy_lsp.core.compilation.graph_enrichment import enrich_requirement_graph

        graph = ScopedRequirementModel()
        ir = CompiledModuleIR(
            actions={
                "ext:send": ActionIR(name="ext:send", is_exported=True),
            },
            success=True,
            source_file="test.ivy",
        )
        enrich_requirement_graph(graph, ir)
        assert "/ext:send" in graph.actions

    def test_action_node_fields(self):
        from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel
        from ivy_lsp.core.compilation.graph_enrichment import enrich_requirement_graph

        graph = ScopedRequirementModel()
        ir = CompiledModuleIR(
            actions={
                "quic_server.send_packet": ActionIR(
                    name="quic_server.send_packet",
                    is_exported=True,
                ),
            },
            success=True,
            source_file="test.ivy",
        )
        enrich_requirement_graph(graph, ir)
        node = graph.actions["/quic_server.send_packet"]
        assert node.id == "/quic_server.send_packet"
        assert node.name == "send_packet"
        assert node.qualified_name == "quic_server.send_packet"
        assert node.file == "test.ivy"
        assert node.line == 0

    def test_skips_failed_ir(self):
        from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel
        from ivy_lsp.core.compilation.graph_enrichment import enrich_requirement_graph

        graph = ScopedRequirementModel()
        ir = CompiledModuleIR.empty("test.ivy")
        enrich_requirement_graph(graph, ir)
        assert len(graph.actions) == 0

    def test_does_not_overwrite_existing_action(self):
        from ivy_lsp.core.analysis.requirement_graph import ActionNode
        from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel
        from ivy_lsp.core.compilation.graph_enrichment import enrich_requirement_graph

        graph = ScopedRequirementModel()
        # Pre-populate with an existing action at line 42
        graph.add_action(
            ActionNode(
                id="/ext:send",
                name="send",
                qualified_name="ext:send",
                file="original.ivy",
                line=42,
                protocol="",
            )
        )
        ir = CompiledModuleIR(
            actions={
                "ext:send": ActionIR(name="ext:send", is_exported=True),
            },
            success=True,
            source_file="test.ivy",
        )
        enrich_requirement_graph(graph, ir)
        # Should keep the original, not overwrite
        assert graph.actions["/ext:send"].file == "original.ivy"
        assert graph.actions["/ext:send"].line == 42

    def test_multiple_actions(self):
        from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel
        from ivy_lsp.core.compilation.graph_enrichment import enrich_requirement_graph

        graph = ScopedRequirementModel()
        ir = CompiledModuleIR(
            actions={
                "ext:send": ActionIR(name="ext:send", is_exported=True),
                "ext:recv": ActionIR(name="ext:recv", is_imported=True),
                "internal.init": ActionIR(name="internal.init"),
            },
            success=True,
            source_file="test.ivy",
        )
        enrich_requirement_graph(graph, ir)
        assert len(graph.actions) == 3
        assert "/ext:send" in graph.actions
        assert "/ext:recv" in graph.actions
        assert "/internal.init" in graph.actions
