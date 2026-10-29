"""Tests for enhanced hover with SemanticModel (Task 12)."""

from unittest.mock import MagicMock

from lsprotocol import types as lsp

from ivy_lsp.core.parsing.symbols import IvySymbol
from ivy_lsp.core.semantic.edges import SemanticEdgeType
from ivy_lsp.core.semantic.model import SemanticModel
from ivy_lsp.core.semantic.nodes import RfcAnnotation, RfcRequirement, SymbolNode
from ivy_lsp.lsp.navigation.hover import (
    _enrich_with_semantic_model,
    format_hover_content,
    get_hover_info,
)


class TestEnrichWithSemanticModel:
    def test_returns_original_when_no_model(self):
        result = _enrich_with_semantic_model(
            "base content",
            "test.ivy",
            lsp.Position(0, 0),
            None,
        )
        assert result == "base content"

    def test_adds_rfc_requirement_text(self):
        model = SemanticModel()
        ann = RfcAnnotation(
            id="test.ivy:2:0",
            file="test.ivy",
            line=2,
            tags=["rfc9000:4.1"],
        )
        req = RfcRequirement(
            id="rfc9000:4.1",
            rfc="RFC9000",
            section="4.1",
            text="senders MUST NOT send data beyond limit",
            level="MUST",
        )
        model.add_node(ann)
        model.add_node(req)

        result = _enrich_with_semantic_model(
            "base",
            "test.ivy",
            lsp.Position(2, 0),
            model,
        )
        assert "RFC9000" in result
        assert "4.1" in result
        assert "MUST" in result


class TestGetHoverInfoWithModel:
    def _make_indexer(self, symbols):
        """Create a mock indexer that returns the given symbols."""
        indexer = MagicMock()
        if symbols:
            from ivy_lsp.core.indexer.workspace_indexer import SymbolLocation

            locations = [
                SymbolLocation(
                    symbol=s,
                    filepath=s.file_path or "",
                    range=s.range,
                )
                for s in symbols
            ]
            indexer.lookup_symbol.return_value = locations
        else:
            indexer.lookup_symbol.return_value = []
        # No scope files, no layers and no endpoint mirrors, so a hover is the
        # same-file row's content and the model's lines alone.
        indexer.get_scope_files_for_file.return_value = set()
        indexer.resolver = None
        indexer.get_endpoint_mirrors_for_file.return_value = []
        return indexer

    def _hover(self, rows, model, filepath, source_lines, line, character):
        """The hover's markdown value at (line, character), with these rows."""
        hover = get_hover_info(
            self._make_indexer(rows),
            filepath,
            lsp.Position(line, character),
            source_lines,
            semantic_model=model,
        )
        assert hover is not None
        return hover.contents.value

    def test_passes_model_to_enrichment(self):
        sym = IvySymbol(
            name="foo",
            kind=lsp.SymbolKind.Function,
            range=(5, 0, 5, 20),
            file_path="test.ivy",
        )
        indexer = self._make_indexer([sym])
        model = SemanticModel()

        result = get_hover_info(
            indexer,
            "test.ivy",
            lsp.Position(5, 8),  # on `foo`; `action` is a reserved word
            ["", "", "", "", "", "action foo = {}"],
            semantic_model=model,
        )
        assert result is not None

    def test_shows_no_params_or_returns_line_from_a_model_node(self):
        row = IvySymbol(
            name="send",
            kind=lsp.SymbolKind.Method,
            range=(5, 0, 5, 37),
            detail="(dst:endpoint, pkt:packet)",
            file_path="test.ivy",
        )
        model = SemanticModel()
        model.add_node(
            SymbolNode(
                id="test.ivy:5:send",
                name="send",
                qualified_name="quic.send",
                kind="action",
                file="test.ivy",
                line=5,
                params=["dst:endpoint", "pkt:packet"],
                return_sort="bool",
            )
        )
        source_lines = ["", "", "", "", "", "action send(dst:endpoint, pkt:packet)"]

        value = self._hover([row], model, "test.ivy", source_lines, 5, 8)

        assert "action send(dst:endpoint, pkt:packet)\n" in value
        assert value == format_hover_content(row)
        assert "*Params:*" not in value
        assert "*Returns:*" not in value

    def test_shows_no_references_line_from_a_model_node(self):
        row = IvySymbol(
            name="foo",
            kind=lsp.SymbolKind.Method,
            range=(5, 0, 5, 15),
            file_path="test.ivy",
        )
        model = SemanticModel()
        node = SymbolNode(
            id="test.ivy:5:foo",
            name="foo",
            qualified_name="foo",
            kind="action",
            file="test.ivy",
            line=5,
        )
        model.add_node(node)
        model.add_edge("other:1", SemanticEdgeType.CONSTRAINS, node.id)
        source_lines = ["", "", "", "", "", "action foo = {}"]

        value = self._hover([row], model, "test.ivy", source_lines, 5, 8)

        assert "action foo\n" in value
        assert value == format_hover_content(row)
        assert "*References:*" not in value

    def test_shows_no_sort_line_from_a_model_node(self):
        row = IvySymbol(
            name="y",
            kind=lsp.SymbolKind.Variable,
            range=(5, 0, 5, 14),
            file_path="test.ivy",
        )
        model = SemanticModel()
        model.add_node(
            SymbolNode(
                id="test.ivy:5:y",
                name="y",
                qualified_name="y",
                kind="individual",
                file="test.ivy",
                line=5,
                sort_name="t",
            )
        )
        source_lines = ["", "", "", "", "", "individual y : t"]

        value = self._hover([row], model, "test.ivy", source_lines, 5, 11)

        assert "individual y\n" in value
        assert value == format_hover_content(row)
        assert "*Sort:*" not in value

    def test_shows_its_own_signature_not_a_namesakes_params(self):
        """Two files each declare an action ``handle`` (bgp_error_code.ivy's shape).

        The model holds both nodes, the first file's first in its name index;
        hovering the second file's declaration shows that declaration alone.
        """
        first = IvySymbol(
            name="handle",
            kind=lsp.SymbolKind.Method,
            range=(2, 4, 2, 47),
            detail="(f:header_subcode, src:bgp_id)",
            file_path="/w/a.ivy",
        )
        second = IvySymbol(
            name="handle",
            kind=lsp.SymbolKind.Method,
            range=(6, 4, 6, 47),
            detail="(f:update_subcode, src:bgp_id)",
            file_path="/w/b.ivy",
        )
        model = SemanticModel()
        for row, params in (
            (first, ["f:header_subcode", "src:bgp_id"]),
            (second, ["f:update_subcode", "src:bgp_id"]),
        ):
            model.add_node(
                SymbolNode(
                    id=f"{row.file_path}:{row.range[0] + 1}:handle",
                    name="handle",
                    qualified_name="handle",
                    kind="action",
                    file=row.file_path,
                    line=row.range[0] + 1,
                    params=params,
                )
            )
        source_lines = [""] * 6 + ["    action handle(f:update_subcode, src:bgp_id)"]

        value = self._hover([first, second], model, "/w/b.ivy", source_lines, 6, 13)

        assert "action handle(f:update_subcode, src:bgp_id)\n" in value
        assert value == format_hover_content(second)
        assert "f:header_subcode" not in value
