"""Tests for ivy_quality context-aware suggestions (P8 fix).

Verifies the scope _resolve_scope gives a request: a named test's scope; for a
named file and no test, the file's own test scope or none, never a test that
holds the file and never the active test; the active scope only when the
request names neither.
"""

from unittest.mock import MagicMock, patch

import pytest


def _scope(test_file, closure, role="client", kind="entry_point"):
    """Return a test scope for *test_file* whose include closure is *closure*."""
    from ivy_lsp.core.analysis.test_scope import TestScope

    return TestScope(
        test_file=test_file,
        include_closure=frozenset(closure),
        exported_actions=frozenset(),
        imported_actions=frozenset(),
        tester_role=role,
        kind=kind,
    )


class TestResolveScopeFilePath:
    """Unit tests for _resolve_scope filePath derivation."""

    def test_a_stack_file_held_by_one_test_is_unscoped(self):
        """A file with no test scope of its own takes no holder's scope."""
        from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel, TestScope

        graph = ScopedRequirementModel()
        scope = TestScope(
            test_file="/fake/test_quic.ivy",
            include_closure=frozenset({"/fake/quic_types.ivy", "/fake/test_quic.ivy"}),
            exported_actions=frozenset({"quic.send"}),
            imported_actions=frozenset(),
            tester_role="client",
            kind="entry_point",
        )
        graph.register_test_scope(scope)

        from ivy_lsp.lsp.visualization import _resolve_scope

        result = _resolve_scope(graph, {"filePath": "/fake/quic_types.ivy"})

        assert result["scoped"] is False
        assert result["testFile"] is None
        assert result["_scope"] is None

    def test_a_file_no_test_holds_is_unscoped_with_an_active_test_set(self):
        """A named file never falls back to the active scope."""
        from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel, TestScope

        graph = ScopedRequirementModel()
        scope = TestScope(
            test_file="/fake/test_quic.ivy",
            include_closure=frozenset({"/fake/quic_types.ivy", "/fake/test_quic.ivy"}),
            exported_actions=frozenset(),
            imported_actions=frozenset(),
            tester_role="client",
            kind="entry_point",
        )
        graph.register_test_scope(scope)
        graph.set_active_test("/fake/test_quic.ivy")

        from ivy_lsp.lsp.visualization import _resolve_scope

        result = _resolve_scope(graph, {"filePath": "/fake/unrelated.ivy"})

        assert result["scoped"] is False
        assert result["testFile"] is None
        assert result["_scope"] is None

    def test_file_path_not_in_any_scope_no_active(self):
        """When filePath doesn't match and no active scope, result is unscoped."""
        from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel, TestScope

        graph = ScopedRequirementModel()
        scope = TestScope(
            test_file="/fake/test_quic.ivy",
            include_closure=frozenset({"/fake/quic_types.ivy", "/fake/test_quic.ivy"}),
            exported_actions=frozenset(),
            imported_actions=frozenset(),
            tester_role="client",
            kind="entry_point",
        )
        graph.register_test_scope(scope)

        from ivy_lsp.lsp.visualization import _resolve_scope

        result = _resolve_scope(graph, {"filePath": "/fake/unrelated.ivy"})

        assert result["scoped"] is False
        assert result["testFile"] is None

    def test_test_file_param_takes_precedence_over_file_path(self):
        """When testFile is provided explicitly, filePath is not used for scope."""
        from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel, TestScope

        graph = ScopedRequirementModel()
        scope_a = TestScope(
            test_file="/fake/test_a.ivy",
            include_closure=frozenset({"/fake/common.ivy", "/fake/test_a.ivy"}),
            exported_actions=frozenset(),
            imported_actions=frozenset(),
            tester_role="client",
            kind="entry_point",
        )
        scope_b = TestScope(
            test_file="/fake/test_b.ivy",
            include_closure=frozenset({"/fake/common.ivy", "/fake/test_b.ivy"}),
            exported_actions=frozenset(),
            imported_actions=frozenset(),
            tester_role="server",
            kind="entry_point",
        )
        graph.register_test_scope(scope_a)
        graph.register_test_scope(scope_b)

        from ivy_lsp.lsp.visualization import _resolve_scope

        result = _resolve_scope(
            graph,
            {"testFile": "/fake/test_b.ivy", "filePath": "/fake/common.ivy"},
        )

        assert result["scoped"] is True
        assert result["testFile"] == "/fake/test_b.ivy"
        assert result["_scope"] is scope_b

    def test_empty_file_path_falls_back_to_active(self):
        """Empty filePath string should not attempt file-based resolution."""
        from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel, TestScope

        graph = ScopedRequirementModel()
        scope = TestScope(
            test_file="/fake/test_quic.ivy",
            include_closure=frozenset({"/fake/test_quic.ivy"}),
            exported_actions=frozenset(),
            imported_actions=frozenset(),
            tester_role="client",
            kind="entry_point",
        )
        graph.register_test_scope(scope)
        graph.set_active_test("/fake/test_quic.ivy")

        from ivy_lsp.lsp.visualization import _resolve_scope

        result = _resolve_scope(graph, {"filePath": ""})

        assert result["scoped"] is True
        assert result["testFile"] == "/fake/test_quic.ivy"
        assert result["_scope"] is scope

    @pytest.mark.parametrize("kind", ["entry_point", "harness"])
    def test_a_file_with_its_own_test_scope_takes_it_whoever_else_holds_it(self, kind):
        """A test base other tests include takes its own scope, never an includer's.

        Includers that sort before the base are added until the graph's own
        iteration of the base's holders starts with one of them, so neither
        the first holder by hash nor the first by path is the base.
        """
        from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel
        from ivy_lsp.lsp.visualization import _resolve_scope

        base = "/fake/zzz_base.ivy"
        graph = ScopedRequirementModel()
        own = _scope(base, {base, "/fake/stack.ivy"}, role="server", kind=kind)
        graph.register_test_scope(own)
        for n in range(64):
            includer = f"/fake/aaa_includer_{n:02d}.ivy"
            graph.register_test_scope(
                _scope(includer, {includer, base, "/fake/stack.ivy"})
            )
            if next(iter(graph.get_tests_for_file(base))) != base:
                break
        assert next(iter(graph.get_tests_for_file(base))) != base
        assert sorted(graph.get_tests_for_file(base))[0] != base

        result = _resolve_scope(graph, {"filePath": base})

        assert result["scoped"] is True
        assert result["testFile"] == base
        assert result["_scope"] is own

    def test_a_stack_file_held_by_tests_of_two_roles_is_unscoped(self):
        """No single holder's scope stands for a file the tests disagree on."""
        from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel
        from ivy_lsp.lsp.visualization import _resolve_scope

        stack = "/fake/quic_frame.ivy"
        graph = ScopedRequirementModel()
        graph.register_test_scope(
            _scope("/fake/client_test.ivy", {"/fake/client_test.ivy", stack})
        )
        graph.register_test_scope(
            _scope(
                "/fake/server_test.ivy",
                {"/fake/server_test.ivy", stack},
                role="server",
            )
        )

        result = _resolve_scope(graph, {"filePath": stack})

        assert result == {"testFile": None, "scoped": False, "_scope": None}

    def test_a_held_file_is_unscoped_with_an_active_test_that_holds_it(self):
        """A named file decides from the request alone, not from the active test."""
        from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel
        from ivy_lsp.lsp.visualization import _resolve_scope

        stack = "/fake/quic_types.ivy"
        test = "/fake/test_quic.ivy"
        graph = ScopedRequirementModel()
        graph.register_test_scope(_scope(test, {test, stack}))
        graph.set_active_test(test)

        result = _resolve_scope(graph, {"filePath": stack})

        assert result == {"testFile": None, "scoped": False, "_scope": None}

    def test_a_request_naming_neither_a_file_nor_a_test_takes_the_active_scope(
        self,
    ):
        """Only a request naming neither a file nor a test takes the active test."""
        from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel
        from ivy_lsp.lsp.visualization import _resolve_scope

        test = "/fake/test_quic.ivy"
        graph = ScopedRequirementModel()
        own = _scope(test, {test, "/fake/quic_types.ivy"})
        graph.register_test_scope(own)
        graph.set_active_test(test)

        result = _resolve_scope(graph, {})

        assert result["scoped"] is True
        assert result["testFile"] == test
        assert result["_scope"] is own


class TestSmartSuggestionsContextFiltering:
    """Integration tests: handle_smart_suggestions uses filePath for scoping."""

    def test_file_path_resolves_to_scope_in_handler(self):
        """When filePath is provided without actionName, suggestions are scoped."""
        from ivy_lsp.lsp.viz_suggestions import handle_smart_suggestions

        server = MagicMock()
        graph = MagicMock()
        graph.snapshot.return_value = MagicMock(
            actions={},
            state_vars={},
            incoming={},
            outgoing={},
            get_requirements_for_action=MagicMock(return_value=[]),
        )

        with patch(
            "ivy_lsp.lsp.visualization._get_requirement_graph",
            return_value=graph,
        ):
            result = handle_smart_suggestions(
                server,
                {"filePath": "/fake/quic_types.ivy", "line": 10},
            )

        assert "suggestions" in result

    def test_non_scoped_graph_returns_all_suggestions(self):
        """When graph is not a ScopedRequirementModel, no scoping is applied."""
        from ivy_lsp.core.analysis.requirement_graph import RequirementGraph
        from ivy_lsp.lsp.visualization import _resolve_scope

        graph = RequirementGraph()

        result = _resolve_scope(graph, {"filePath": "/fake/quic_types.ivy"})

        assert result["scoped"] is False
        assert result["testFile"] is None
