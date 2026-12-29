"""A requirement graph that keeps what a compile gives it."""

from __future__ import annotations

from ivy_lsp.core.analysis.requirement_graph import RequirementGraph


class RecordingGraph(RequirementGraph):
    """A requirement graph that records the actions it is given."""

    def record_compile_found(self, test_file, order, actions) -> bool:
        for action in actions.values():
            self.actions.setdefault(action.id, action)
        return True

    def get_tests_for_file(self, filepath):
        """Every file is a test of its own here, so a bulk pass filters none."""
        return frozenset({filepath})
