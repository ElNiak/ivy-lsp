"""Tests for enhanced hover with SemanticModel (Task 12)."""

from unittest.mock import MagicMock

from lsprotocol import types as lsp

from ivy_lsp.core.adapters.ast_enrichment_adapter import AstEnrichmentAdapter
from ivy_lsp.core.adapters.null_adapter import NullCompilerAdapter
from ivy_lsp.core.parsing.parser_session import IvyParserWrapper
from ivy_lsp.core.parsing.symbols import IvySymbol
from ivy_lsp.core.semantic.analysis_pipeline import AnalysisPipeline
from ivy_lsp.core.semantic.edges import SemanticEdgeType
from ivy_lsp.core.semantic.model import SemanticModel
from ivy_lsp.core.semantic.nodes import RfcAnnotation, RfcRequirement, SymbolNode
from ivy_lsp.lsp.navigation.hover import format_hover_content, get_hover_info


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

    def test_shows_the_row_alone_without_a_model(self):
        row = IvySymbol(
            name="cid",
            kind=lsp.SymbolKind.Class,
            range=(0, 0, 0, 8),
            file_path="test.ivy",
        )

        value = self._hover([row], None, "test.ivy", ["type cid"], 0, 5)

        assert value == format_hover_content(row)

    def test_adds_rfc_requirement_text(self):
        """The cursor's line has an annotation: the text of its requirement follows."""
        row = IvySymbol(
            name="cid",
            kind=lsp.SymbolKind.Class,
            range=(0, 0, 0, 8),
            file_path="test.ivy",
        )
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
        source_lines = ["type cid", "relation r(X:cid)", "relation s(X:cid)"]

        annotated = self._hover([row], model, "test.ivy", source_lines, 2, 13)

        assert annotated.startswith(format_hover_content(row))
        assert (
            "**RFC9000 4.1** (MUST): senders MUST NOT send data beyond limit"
            in annotated
        )
        beside = self._hover([row], model, "test.ivy", source_lines, 1, 13)
        assert beside == format_hover_content(row)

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
        model.add_edge("other:1", SemanticEdgeType.CALLS, node.id)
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

    def test_the_fallback_prints_a_tier2_action_as_declared(self):
        """With no row for the word, the fallback reads Tier 2's node.

        The node comes from Ivy's real parse, whose formal names carry ``fml:``;
        the signature shows them as declared, with every return.
        """
        path = "/w/tier2_send.ivy"
        source = (
            "#lang ivy1.7\ntype cid\naction send(src:cid, dst:cid) returns (ok:bool)\n"
        )
        parser = IvyParserWrapper()
        result = parser.parse(source, path)
        assert result.success, result.errors
        model = SemanticModel()
        AnalysisPipeline(
            model, parser, AstEnrichmentAdapter(), NullCompilerAdapter()
        ).run_tier2(source, path, parse_result=result, rfc_annotations=[])
        assert [n.tier for n in model.get_nodes_by_name("send")] == ["tier2"]

        value = self._hover([], model, path, source.splitlines(), 2, 8)

        assert "action send(src:cid, dst:cid) returns (ok:bool)\n" in value
        assert "fml:" not in value
