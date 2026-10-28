"""Completion's item detail is its row's alone (engine-landing 376).

Each case goes through the handler ``register`` puts on the server, the seam an
editor reaches, with a semantic model on the server. The item's detail must
still be the row's own (``detail_with_keyword``), with nothing of the model
appended: a lookup by bare name reaches another declaration of the same name,
and tier 2's action nodes carry Ivy's ``fml:`` names.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from lsprotocol import types as lsp

from ivy_lsp.core.adapters.ast_enrichment_adapter import AstEnrichmentAdapter
from ivy_lsp.core.adapters.null_adapter import NullCompilerAdapter
from ivy_lsp.core.parsing.ast_to_symbols import ast_to_symbols
from ivy_lsp.core.parsing.parser_session import IvyParserWrapper
from ivy_lsp.core.semantic.analysis_pipeline import AnalysisPipeline
from ivy_lsp.core.semantic.model import SemanticModel
from ivy_lsp.core.semantic.nodes import SymbolNode
from ivy_lsp.lsp.completion import register
from ivy_lsp.lsp.navigation.hover import detail_with_keyword

FILENAME = "/x/completion_detail.ivy"
URI = "file:///x/completion_detail.ivy"

OBJECT_SOURCE = (
    "#lang ivy1.7\n" "type t\n" "object idx = {\n" "    relation succ(X:t, Y:t)\n" "}\n"
)
ACTION_SOURCE = (
    "#lang ivy1.7\n"
    "type cid\n"
    "action send(src:cid, dst:cid) returns (ok:bool)\n"
    "implement send {\n"
    "    ok := true\n"
    "}\n"
)


class _Indexer:
    """The two lookups completion asks of an indexer, over fixed rows."""

    requirement_graph = None

    def __init__(self, rows):
        self._rows = rows

    def get_symbols_in_scope(self, filepath):
        return self._rows

    def lookup_qualified_symbols(self, name):
        return [row for row in self._rows if row.name == name]


def _parse(source):
    """Ivy's parser, its result and its rows for *source*."""
    parser = IvyParserWrapper()
    result = parser.parse(source, FILENAME)
    return parser, result, ast_to_symbols(result.ast, FILENAME, source)


def _live_model(source):
    """The model a full-mode server's tier 2 writes for *source*."""
    parser, result, _ = _parse(source)
    model = SemanticModel()
    AnalysisPipeline(
        model, parser, AstEnrichmentAdapter(), NullCompilerAdapter()
    ).run_tier2(source, FILENAME, parse_result=result, rfc_annotations=[])
    return model


def _namesake_model():
    """A model holding another file's ``succ``, over other sorts."""
    model = SemanticModel()
    model.add_node(
        SymbolNode(
            id="/x/other.ivy:4:other.succ:SymbolNode",
            name="succ",
            qualified_name="other.succ",
            kind="relation",
            file="/x/other.ivy",
            line=4,
            params=["X:other.t", "Y:other.t"],
            return_sort="bool",
        )
    )
    return model


def _signed_nodes(model, name):
    """The model's symbol nodes named *name* that carry parameters."""
    return [
        node
        for node in model.get_nodes_by_name(name)
        if isinstance(node, SymbolNode) and node.params
    ]


def _completion_handler(rows, model, line):
    """The registered completion handler of a server holding *rows* and *model*."""
    server = MagicMock()
    server.indexer = _Indexer(rows)
    server.semantic_model = model
    server.workspace.get_text_document.return_value = SimpleNamespace(source=line)
    handlers: dict = {}

    def feature(*registration):
        def decorator(fn):
            handlers[registration[0]] = fn
            return fn

        return decorator

    server.feature = feature
    register(server)
    return handlers[lsp.TEXT_DOCUMENT_COMPLETION]


async def _details(rows, model, line, label):
    """Each detail the handler gives an item labelled *label*, at the end of *line*."""
    handler = _completion_handler(rows, model, line)
    params = lsp.CompletionParams(
        text_document=lsp.TextDocumentIdentifier(uri=URI),
        position=lsp.Position(line=0, character=len(line)),
    )
    items = await handler(params)
    return [item.detail for item in items if item.label == label]


def _row(rows, name, keyword):
    """The one row named *name* written with *keyword*, at any depth."""
    found = []
    stack = list(rows)
    while stack:
        row = stack.pop()
        if row.name == name and row.decl_keyword == keyword:
            found.append(row)
        stack.extend(row.children)
    assert len(found) == 1, found
    return found[0]


class TestTheItemDetailIsTheRows:
    @pytest.mark.parametrize("line", ["su", "idx.su"], ids=["general", "dot-access"])
    async def test_another_files_namesake_adds_nothing(self, line):
        _, _, rows = _parse(OBJECT_SOURCE)
        succ = _row(rows, "succ", "relation")
        model = _namesake_model()
        assert _signed_nodes(model, "succ")

        details = await _details(rows, model, line, "succ")

        assert details == [detail_with_keyword(succ)]
        assert details == ["relation (X:t, Y:t) : bool"]

    async def test_a_live_tier2_model_adds_no_fml_names(self):
        _, _, rows = _parse(ACTION_SOURCE)
        model = _live_model(ACTION_SOURCE)
        assert _signed_nodes(model, "send")

        details = await _details(rows, model, "send", "send")

        assert details == ["action (src:cid, dst:cid) returns (ok:bool)"]

    async def test_a_statement_row_reads_its_statement(self):
        _, _, rows = _parse(ACTION_SOURCE)
        statement = _row(rows, "send", "implement")
        assert statement.detail == "implement send"
        model = _live_model(ACTION_SOURCE)
        assert _signed_nodes(model, "send")

        details = await _details([statement], model, "send", "send")

        assert details == ["implement send"]
