"""Tests for coverage hint diagnostics and pattern code actions."""

import pytest  # noqa: F401

from ivy_lsp.core.analysis.orphan_basis import orphan_basis
from ivy_lsp.core.analysis.requirement_graph import (
    ActionNode,
    EdgeType,
    RequirementGraph,
    RequirementNode,
    StateVarNode,
)
from ivy_lsp.core.coverage_hints import compute_coverage_hints
from tests.helpers.declaring_model import declaring_model


def _build_hint_graph():
    graph = RequirementGraph()
    # Requirements FIRST (add_file_requirements calls remove_file internally)
    r1 = RequirementNode(
        id="/test/quic.ivy:12",
        kind="ensure",
        formula_text="pkt_count(C) = old + 1",
        line=12,
        start_col=0,
        file="/test/quic.ivy",
        monitor_action="send_pkt",
        mixin_kind="after",
    )
    graph.add_file_requirements("/test/quic.ivy", [r1])
    graph.add_action(
        ActionNode(
            id="/send_pkt",
            name="send_pkt",
            qualified_name="quic.send_pkt",
            file="/test/quic.ivy",
            line=10,
            protocol="",
        )
    )
    # Action with no monitors
    graph.add_action(
        ActionNode(
            id="/idle",
            name="idle",
            qualified_name="quic.idle",
            file="/test/quic.ivy",
            line=30,
            protocol="",
        )
    )
    # State var written but not guarded
    graph.add_state_var(
        StateVarNode(
            id="/pkt_count",
            name="pkt_count",
            qualified_name="quic.pkt_count",
            file="/test/quic.ivy",
            line=4,
            is_relation=False,
            protocol="",
        )
    )
    graph.add_edge("/send_pkt", EdgeType.WRITES, "/pkt_count")
    return graph


class TestComputeCoverageHints:
    def test_returns_empty_with_no_graph(self):
        result = compute_coverage_hints(None, "/test/quic.ivy")
        assert result == []

    def test_detects_action_with_no_monitors(self):
        graph = _build_hint_graph()
        result = compute_coverage_hints(graph, "/test/quic.ivy")
        messages = [h.message for h in result]
        assert any("idle" in m and "constraining it" in m for m in messages)

    def test_detects_unguarded_state_var(self):
        graph = _build_hint_graph()
        result = compute_coverage_hints(graph, "/test/quic.ivy")
        messages = [h.message for h in result]
        assert any("pkt_count" in m and "written" in m.lower() for m in messages)

    def test_hints_have_required_fields(self):
        graph = _build_hint_graph()
        result = compute_coverage_hints(graph, "/test/quic.ivy")
        for hint in result:
            assert hasattr(hint, "line")
            assert hasattr(hint, "message")
            assert hasattr(hint, "severity")

    def test_no_false_positive_for_monitored_action(self):
        """send_pkt has a requirement, so it should not appear as unmonitored."""
        graph = _build_hint_graph()
        result = compute_coverage_hints(graph, "/test/quic.ivy")
        assert not any(
            h.code == "ivy.action.noMonitor" and "send_pkt" in h.message for h in result
        )

    def test_hint_codes_present(self):
        """Each hint must carry a diagnostic code string."""
        graph = _build_hint_graph()
        result = compute_coverage_hints(graph, "/test/quic.ivy")
        for hint in result:
            assert hint.code is not None
            assert hint.code.startswith("ivy.")

    def test_filters_by_file(self):
        """Hints for a file that has no nodes should be empty."""
        graph = _build_hint_graph()
        result = compute_coverage_hints(graph, "/other/file.ivy")
        assert result == []

    def test_template_snippet_present_for_no_monitor(self):
        """Unmonitored-action hints should include a template snippet."""
        graph = _build_hint_graph()
        result = compute_coverage_hints(graph, "/test/quic.ivy")
        no_monitor_hints = [h for h in result if h.code == "ivy.action.noMonitor"]
        assert len(no_monitor_hints) > 0
        for hint in no_monitor_hints:
            assert hint.suggested_fix is not None
            assert "after" in hint.suggested_fix or "before" in hint.suggested_fix

    def test_guarded_var_not_flagged(self):
        """A state var that is read by a requirement should not be flagged."""
        graph = _build_hint_graph()
        # Add a READS edge so pkt_count becomes guarded
        graph.add_edge("/test/quic.ivy:12", EdgeType.READS, "/pkt_count")
        result = compute_coverage_hints(graph, "/test/quic.ivy")
        messages = [h.message for h in result]
        assert not any("pkt_count" in m and "written" in m.lower() for m in messages)


def test_dead_guard_detected():
    graph = RequirementGraph()
    r1 = RequirementNode(
        id="/test/frame.ivy:10",
        kind="require",
        formula_text="false",
        line=10,
        start_col=0,
        file="/test/frame.ivy",
        monitor_action="frame.handle",
        mixin_kind="before",
    )
    graph.add_file_requirements("/test/frame.ivy", [r1])
    graph.add_action(
        ActionNode(
            id="/frame.handle",
            name="handle",
            qualified_name="frame.handle",
            file="/test/frame.ivy",
            line=8,
            protocol="",
        )
    )
    hints = compute_coverage_hints(graph, "/test/frame.ivy")
    dead = [h for h in hints if h.code == "ivy.require.deadGuard"]
    assert len(dead) == 1
    assert dead[0].line == 10
    assert (
        "unreachable" in dead[0].message.lower()
        or "dead guard" in dead[0].message.lower()
    )


def test_normal_require_not_flagged_as_dead():
    graph = RequirementGraph()
    r1 = RequirementNode(
        id="/test/quic.ivy:5",
        kind="require",
        formula_text="pkt.seq_num > 0",
        line=5,
        start_col=0,
        file="/test/quic.ivy",
        monitor_action="send_pkt",
        mixin_kind="before",
    )
    graph.add_file_requirements("/test/quic.ivy", [r1])
    graph.add_action(
        ActionNode(
            id="/send_pkt",
            name="send_pkt",
            qualified_name="quic.send_pkt",
            file="/test/quic.ivy",
            line=3,
            protocol="",
        )
    )
    hints = compute_coverage_hints(graph, "/test/quic.ivy")
    dead = [h for h in hints if h.code == "ivy.require.deadGuard"]
    assert len(dead) == 0


def test_unused_state_var_detected():
    graph = RequirementGraph()
    r1 = RequirementNode(
        id="/test/quic.ivy:30",
        kind="require",
        formula_text="pkt_count(C) > 0",
        line=30,
        start_col=0,
        file="/test/quic.ivy",
        monitor_action="send_pkt",
        mixin_kind="before",
    )
    # add_file_requirements calls remove_file first, so state vars must be
    # added after this call to survive.
    graph.add_file_requirements("/test/quic.ivy", [r1])
    graph.add_state_var(
        StateVarNode(
            id="/orphaned_var",
            name="orphaned_var",
            qualified_name="quic.orphaned_var",
            file="/test/quic.ivy",
            line=20,
            is_relation=True,
            protocol="",
        )
    )
    # Add a used var for contrast
    graph.add_state_var(
        StateVarNode(
            id="/pkt_count",
            name="pkt_count",
            qualified_name="quic.pkt_count",
            file="/test/quic.ivy",
            line=22,
            is_relation=True,
            protocol="",
        )
    )
    graph.add_action(
        ActionNode(
            id="/send_pkt",
            name="send_pkt",
            qualified_name="quic.send_pkt",
            file="/test/quic.ivy",
            line=28,
            protocol="",
        )
    )
    known_vars = {"": {"orphaned_var", "pkt_count"}}
    graph.wire_state_var_edges(known_vars)

    hints = compute_coverage_hints(graph, "/test/quic.ivy")
    unused = [h for h in hints if h.code == "ivy.state.unusedStateVar"]
    assert len(unused) == 1
    assert unused[0].line == 20
    assert "orphaned_var" in unused[0].message


class TestCoverageHintDiagnosticTags:
    """M1: Coverage hint diagnostics should use DiagnosticTag.Unnecessary."""

    def test_coverage_hints_carry_unnecessary_tag(self):
        from unittest.mock import MagicMock

        from lsprotocol import types as lsp

        from ivy_lsp.lsp.diagnostics.compute import compute_diagnostics

        graph = _build_hint_graph()
        indexer = MagicMock()
        indexer.requirement_graph = graph
        indexer.include_graph = None
        indexer.resolver = MagicMock()

        fake_result = MagicMock()
        fake_result.success = True
        fake_result.errors = []

        source = "#lang ivy1.7\n\ntype cid\n\nrelation pkt_count(C:cid)\n\n"
        # Add enough lines so line 30 (idle action) exists
        source += "\n" * 24 + "action idle(x:cid)\n" + "action send_pkt(x:cid)\n"
        diags = compute_diagnostics(
            None,
            source,
            "/test/quic.ivy",
            indexer=indexer,
            parse_result=fake_result,
        )

        # After IvyDiagnostic migration, coverage hints from compute_coverage_hints
        # have the Unnecessary tag (set in compute.py at the LSP boundary).
        # Semantic-path diagnostics with the same codes do NOT have the tag.
        # Assert that at least one diagnostic in the full result carries the tag,
        # confirming the coverage-hints path is wiring Unnecessary correctly.
        tagged_diags = [
            d for d in diags if d.tags and lsp.DiagnosticTag.Unnecessary in d.tags
        ]
        assert len(tagged_diags) > 0, (
            "Expected at least one diagnostic with DiagnosticTag.Unnecessary "
            "from the coverage hints path"
        )
        for d in tagged_diags:
            assert d.tags is not None
            assert lsp.DiagnosticTag.Unnecessary in d.tags


def test_orphaned_hook_detected():
    graph = RequirementGraph()
    r1 = RequirementNode(
        id="/test/shim.ivy:15",
        kind="require",
        formula_text="pkt.type = initial",
        line=15,
        start_col=0,
        file="/test/shim.ivy",
        monitor_action="send_ack_elicting_packet",  # typo
        mixin_kind="before",
    )
    graph.add_file_requirements("/test/shim.ivy", [r1])
    # Add a real action with correct spelling
    graph.add_action(
        ActionNode(
            id="/send_ack_eliciting_packet",
            name="send_ack_eliciting_packet",
            qualified_name="quic.send_ack_eliciting_packet",
            file="/test/quic.ivy",
            line=10,
            protocol="",
        )
    )
    # populate_actions_from_symbols backfills the typo'd action; the graph's
    # node for it declares nothing.
    graph.populate_actions_from_symbols([])

    hints = compute_coverage_hints(
        graph, "/test/shim.ivy", basis=orphan_basis(declaring_model_of(graph))
    )
    orphaned = [h for h in hints if h.code == "ivy.monitor.orphanedHook"]
    assert len(orphaned) == 1
    assert "send_ack_elicting_packet" in orphaned[0].message


def test_valid_monitor_not_flagged():
    graph = RequirementGraph()
    # Requirements first — add_file_requirements calls remove_file internally
    r1 = RequirementNode(
        id="/test/quic.ivy:20",
        kind="require",
        formula_text="pkt.seq > 0",
        line=20,
        start_col=0,
        file="/test/quic.ivy",
        monitor_action="send_pkt",
        mixin_kind="before",
    )
    graph.add_file_requirements("/test/quic.ivy", [r1])
    # Action added after requirements so remove_file doesn't wipe it
    graph.add_action(
        ActionNode(
            id="/send_pkt",
            name="send_pkt",
            qualified_name="quic.send_pkt",
            file="/test/quic.ivy",
            line=10,
            protocol="",
        )
    )
    graph.populate_actions_from_symbols([])

    hints = compute_coverage_hints(
        graph, "/test/quic.ivy", basis=orphan_basis(declaring_model_of(graph))
    )
    orphaned = [h for h in hints if h.code == "ivy.monitor.orphanedHook"]
    assert len(orphaned) == 0


class TestNoMonitorHasOneProducer:
    """Two producers answered the same question for the same action.

    ``compute_requirement_diagnostics`` locates actions by regex and
    ``compute_coverage_hints`` reads them off the requirement graph, and both
    then ask that graph whether the action has monitors. An unmonitored action
    therefore collected two Hints differing only in wording. Where a graph
    exists the graph-based producer wins, because it carries the token-precise
    spans Phase 5.2b added -- the same rule already applied to
    ``ivy.action.unguardedWrite`` a few lines above the suppression.
    """

    @staticmethod
    def _run():
        from unittest.mock import MagicMock

        from ivy_lsp.lsp.diagnostics.compute import compute_diagnostics

        indexer = MagicMock()
        indexer.requirement_graph = _build_hint_graph()
        indexer.include_graph = None
        indexer.resolver = MagicMock()

        parse_result = MagicMock()
        parse_result.success = True
        parse_result.errors = []

        source = "#lang ivy1.7\n\ntype cid\n\nrelation pkt_count(C:cid)\n\n"
        source += "\n" * 24 + "action idle(x:cid)\n" + "action send_pkt(x:cid)\n"
        return compute_diagnostics(
            None,
            source,
            "/test/quic.ivy",
            indexer=indexer,
            parse_result=parse_result,
        )

    def test_one_diagnostic_per_unmonitored_action(self):
        no_monitor = [
            d for d in self._run() if getattr(d, "code", None) == "ivy.action.noMonitor"
        ]
        assert len(no_monitor) == 1, [d.message for d in no_monitor]

    def test_the_surviving_one_is_the_graph_producer(self):
        """Identified by wording: the regex producer says 'in scope'."""
        no_monitor = [
            d for d in self._run() if getattr(d, "code", None) == "ivy.action.noMonitor"
        ]
        assert "constraining it" in no_monitor[0].message


def declaring_model_of(graph):
    """A model declaring the graph's actions, the backfilled one left out.

    ``populate_actions_from_symbols`` makes a node at the monitor's own place for
    a target no symbol declares; the model declares only the others.
    """
    real = type(graph)()
    for node in graph.actions.values():
        if not any(
            req.file == node.file and req.line == node.line
            for req in graph.requirements.values()
        ):
            real.add_action(node)
    return declaring_model(real)
