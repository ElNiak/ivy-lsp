"""Tests for workspace-scoped diagnostic filtering."""

import pytest
from lsprotocol import types as lsp

from ivy_lsp.core.semantic.model import SemanticModel
from ivy_lsp.core.semantic.nodes import SymbolNode


@pytest.mark.unit
class TestShadowDiagnosticScoping:
    """Bug 3: Shadow diagnostics must not cross workspace boundaries."""

    def _make_model(self, nodes):
        model = SemanticModel()
        for n in nodes:
            model.add_node(n)
        return model

    def test_cross_protocol_shadow_suppressed(self):
        """Same-named symbols in different protocols produce no shadow diagnostic."""
        from ivy_lsp.lsp.diagnostics.compute import compute_semantic_diagnostics

        model = self._make_model(
            [
                SymbolNode(
                    id=(
                        "/ws/protocol-testing/bgp/bgp_shims/bgp_shim.ivy"
                        ":61:show_connected"
                    ),
                    name="show_connected",
                    qualified_name="show_connected",
                    kind="action",
                    file="/ws/protocol-testing/bgp/bgp_shims/bgp_shim.ivy",
                    line=60,
                ),
                SymbolNode(
                    id=(
                        "/ws/protocol-testing/quic/quic_tests/quic_test.ivy"
                        ":256:show_connected"
                    ),
                    name="show_connected",
                    qualified_name="show_connected",
                    kind="action",
                    file="/ws/protocol-testing/quic/quic_tests/quic_test.ivy",
                    line=255,
                ),
            ]
        )

        source = "#lang ivy1.7\n" + "\n" * 60 + "action show_connected\n"
        filepath = "/ws/protocol-testing/bgp/bgp_shims/bgp_shim.ivy"

        diags = compute_semantic_diagnostics(model, filepath, source)
        shadow_diags = [d for d in diags if d.code == "ivy.include.shadowDeclaration"]
        assert len(shadow_diags) == 0

    def test_same_protocol_shadow_reported(self):
        """Same-named symbols in the same protocol produce a shadow diagnostic."""
        from ivy_lsp.lsp.diagnostics.compute import compute_semantic_diagnostics

        model = self._make_model(
            [
                SymbolNode(
                    id=(
                        "/ws/protocol-testing/bgp/bgp_shims/bgp_shim.ivy"
                        ":61:show_connected"
                    ),
                    name="show_connected",
                    qualified_name="show_connected",
                    kind="action",
                    file="/ws/protocol-testing/bgp/bgp_shims/bgp_shim.ivy",
                    line=60,
                ),
                SymbolNode(
                    id=(
                        "/ws/protocol-testing/bgp/bgp_utils/helpers.ivy"
                        ":10:show_connected"
                    ),
                    name="show_connected",
                    qualified_name="show_connected",
                    kind="action",
                    file="/ws/protocol-testing/bgp/bgp_utils/helpers.ivy",
                    line=9,
                ),
            ]
        )

        source = "#lang ivy1.7\n" + "\n" * 60 + "action show_connected\n"
        filepath = "/ws/protocol-testing/bgp/bgp_shims/bgp_shim.ivy"

        diags = compute_semantic_diagnostics(model, filepath, source)
        shadow_diags = [d for d in diags if d.code == "ivy.include.shadowDeclaration"]
        assert len(shadow_diags) == 1


from unittest.mock import MagicMock


@pytest.mark.unit
class TestLspLintResolvesThroughResolve:
    """The LSP lint answers an include through ``IncludeResolver.resolve`` only."""

    class _SpyResolver:
        """Only ``resolve`` exists on this spy.

        A call to any other resolution entry point raises AttributeError, so
        the lint cannot take a second chain.
        """

        def __init__(self, answer, known_files=()):
            self._answer = answer
            self.calls = []
            self._known_files = list(known_files)
            self._partition_staging = {"some_partition": "/ws/staging/some_partition"}

        def resolve(self, name, from_file):
            self.calls.append((name, from_file))
            return self._answer

        def find_all_ivy_files(self):
            return list(self._known_files)

    def _lint(self, resolver):
        from ivy_lsp.lsp.diagnostics.compute import check_structural_issues

        indexer = MagicMock()
        indexer.resolver = resolver
        source = "#lang ivy1.7\n\ninclude quic_types\n"
        filepath = "/ws/protocol-testing/quic/quic_stack/test.ivy"
        diags = check_structural_issues(source, filepath, indexer=indexer)
        return filepath, [d for d in diags if "Unresolved include" in d.message]

    def test_a_populated_partition_staging_still_resolves_through_resolve(self):
        resolver = self._SpyResolver("/ws/quic_types.ivy")

        filepath, unresolved = self._lint(resolver)

        assert resolver.calls == [("quic_types", filepath)]
        assert unresolved == []

    def test_resolve_returning_none_is_reported_unresolved(self):
        resolver = self._SpyResolver(None)

        _filepath, unresolved = self._lint(resolver)

        assert len(resolver.calls) == 1
        assert len(unresolved) == 1

    def test_a_same_basename_file_in_another_layer_never_resolves_an_include(self):
        """The basename map only suggests near misses; ``resolve`` is the one chain.

        A lint that tried the basename map before (or instead of) ``resolve``
        would find ``quic_types.ivy`` here and report nothing. ``resolve``
        answers ``None``, so exactly one unresolved include is reported, and
        no near-miss fires: ``_find_near_miss`` skips the exact-name candidate.
        """
        resolver = self._SpyResolver(
            None, known_files=["/ws/protocol-testing/bgp/bgp_stack/quic_types.ivy"]
        )

        _filepath, unresolved = self._lint(resolver)

        assert len(resolver.calls) == 1
        assert len(unresolved) == 1
        assert unresolved[0].message == "Unresolved include: quic_types"

    def test_an_unresolved_include_with_a_close_basename_is_a_near_miss(self):
        """The LSP lint hands the resolver's basename map to the near-miss hint."""
        from ivy_lsp.lsp.diagnostics.compute import check_structural_issues

        resolver = self._SpyResolver(
            None, known_files=["/ws/protocol-testing/quic/quic_stack/quic_type.ivy"]
        )
        indexer = MagicMock()
        indexer.resolver = resolver
        source = "#lang ivy1.7\n\ninclude quic_types\n"

        diags = check_structural_issues(
            source, "/ws/protocol-testing/quic/quic_stack/test.ivy", indexer=indexer
        )

        near = [d for d in diags if d.code == "ivy.include.nearMiss"]
        assert len(near) == 1
        assert "Did you mean 'quic_type'?" in near[0].message
        assert not [d for d in diags if "Unresolved include" in d.message]


@pytest.mark.unit
class TestCollisionCountFiltering:
    """Bug 2: Collision count must only count within active layers."""

    def _make_ctx(self, resolver):
        from ivy_lsp.mcp.context import ToolContext

        ctx = ToolContext.__new__(ToolContext)
        ctx.workspace_root = "/ws"
        ctx.workspace_config = MagicMock()
        ctx.workspace_config.workspace_layers = []
        ctx.include_resolver = resolver

        ws = MagicMock()
        ws.active_group = "test-group"
        ws.active_layers = list(resolver._active_layers)
        ws.set_by = "test"
        ctx.active_workspace = ws

        return ctx

    def test_cross_protocol_collisions_excluded(self):
        """Collisions between files in different protocols should not be counted."""
        resolver = MagicMock()
        resolver._file_to_layer = {
            "/ws/protocol-testing/bgp/bgp_stack/types.ivy": "bgp",
            "/ws/protocol-testing/quic/quic_stack/types.ivy": "quic",
        }
        resolver._active_layers = {"bgp"}
        resolver._collision_map = {
            "types.ivy": [
                "/ws/protocol-testing/bgp/bgp_stack/types.ivy",
                "/ws/protocol-testing/quic/quic_stack/types.ivy",
            ]
        }

        result = self._make_ctx(resolver).build_context_metadata()
        assert result["collisions_in_scope"] == 0

    def test_same_protocol_collisions_counted(self):
        """Collisions between files in the same protocol should be counted."""
        resolver = MagicMock()
        resolver._file_to_layer = {
            "/ws/protocol-testing/quic/quic_stack/types.ivy": "quic",
            "/ws/protocol-testing/quic/quic_utils/types.ivy": "quic",
        }
        resolver._active_layers = {"quic"}
        resolver._collision_map = {
            "types.ivy": [
                "/ws/protocol-testing/quic/quic_stack/types.ivy",
                "/ws/protocol-testing/quic/quic_utils/types.ivy",
            ]
        }

        result = self._make_ctx(resolver).build_context_metadata()
        assert result["collisions_in_scope"] == 1
