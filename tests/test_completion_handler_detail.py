"""Completion's item detail is its row's alone (engine-landing 376).

Each case goes through the handler ``register`` puts on the server, the seam an
editor reaches, with a semantic model on the server. The item's detail must
still be the row's own (``detail_with_keyword``), with nothing of the model
appended: a lookup by bare name reaches another declaration of the same name,
and tier 2's action nodes carried Ivy's ``fml:`` names until engine-landing 411.

A label's item is made from one row, the one ``rank_label_rows`` puts first, so a
declaration's detail wins over a statement row (``after send``) whichever the walk
meets first; a synthetic row (``send[after1]``) is no item; and a list cut at
``MAX_COMPLETIONS`` is marked incomplete, so the editor asks again as the user
types (engine-landing 388).
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from lsprotocol import types as lsp
from lsprotocol.types import SymbolKind

from ivy_lsp.core.adapters.ast_enrichment_adapter import AstEnrichmentAdapter
from ivy_lsp.core.adapters.null_adapter import NullCompilerAdapter
from ivy_lsp.core.parsing.ast_to_symbols import ast_to_symbols
from ivy_lsp.core.parsing.parser_session import IvyParserWrapper
from ivy_lsp.core.parsing.symbols import IvySymbol
from ivy_lsp.core.semantic.analysis_pipeline import AnalysisPipeline
from ivy_lsp.core.semantic.model import SemanticModel
from ivy_lsp.core.semantic.nodes import SymbolNode
from ivy_lsp.lsp.completion import MAX_COMPLETIONS, register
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
AFTER_SOURCE = (
    "#lang ivy1.7\n"
    "type cid\n"
    "action send(src:cid, dst:cid) returns (ok:bool)\n"
    "after send {\n"
    "}\n"
)
# Another file in the edited file's scope: a declaration moved there is farther
# by scope than a statement row of the edited file (bgp_fsm.ivy's ``after X``).
PROTO = "/x/proto.ivy"


class _Indexer:
    """What completion asks of an indexer, over fixed rows and file names."""

    requirement_graph = None

    def __init__(self, rows, files=()):
        self._rows = rows
        self.resolver = SimpleNamespace(find_all_ivy_files=lambda: list(files))

    def get_symbols_in_scope(self, filepath):
        return self._rows

    def get_scope_files_for_file(self, filepath):
        return {FILENAME, PROTO}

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


def _completion_handler(rows, model, line, files=()):
    """The registered completion handler of a server holding *rows* and *model*."""
    server = MagicMock()
    server.indexer = _Indexer(rows, files)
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


async def _reply(rows, line, model=None, files=()):
    """The handler's reply at the end of *line*."""
    handler = _completion_handler(rows, model, line, files)
    params = lsp.CompletionParams(
        text_document=lsp.TextDocumentIdentifier(uri=URI),
        position=lsp.Position(line=0, character=len(line)),
    )
    return await handler(params)


async def _details(rows, model, line, label):
    """Each detail the handler gives an item labelled *label*, at the end of *line*."""
    reply = await _reply(rows, line, model)
    return [item.detail for item in reply.items if item.label == label]


async def _labels(rows, line):
    """The labels of the handler's items at the end of *line*."""
    return [item.label for item in (await _reply(rows, line)).items]


def _named(count):
    """*count* hand-built type rows ``zq0``, ``zq1``, … (no keyword starts ``zq``)."""
    return [
        IvySymbol(
            name=f"zq{i}",
            kind=SymbolKind.Class,
            range=(i + 1, 0, i + 1, 9),
            file_path=FILENAME,
            decl_keyword="type",
        )
        for i in range(count)
    ]


def _object(name, children):
    """A hand-built object row holding *children*."""
    return IvySymbol(
        name=name,
        kind=SymbolKind.Module,
        range=(1, 0, 1, 9),
        children=children,
        file_path=FILENAME,
        decl_keyword="object",
    )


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


class TestOneRowPerLabel:
    """Engine-landing 388: one row per label, no synthetic row, an honest cut."""

    async def test_a_statement_row_walked_first_gives_the_declarations_detail(self):
        _, _, rows = _parse(AFTER_SOURCE)
        after = _row(rows, "send", "after")
        action = replace(_row(rows, "send", "action"), file_path=PROTO)
        assert detail_with_keyword(after) == "after send"

        details = await _details([after, action], None, "send", "send")

        assert details == ["action (src:cid, dst:cid) returns (ok:bool)"]

    async def test_dot_access_gives_the_declarations_detail(self):
        _, _, rows = _parse(AFTER_SOURCE)
        after = _row(rows, "send", "after")
        action = replace(_row(rows, "send", "action"), file_path=PROTO)

        details = await _details(
            [_object("idx", [after, action])], None, "idx.se", "send"
        )

        assert details == ["action (src:cid, dst:cid) returns (ok:bool)"]

    async def test_a_synthetic_row_is_no_item(self):
        _, _, rows = _parse(AFTER_SOURCE)
        assert any(row.synthetic for row in rows)

        labels = await _labels(rows, "send")

        assert labels == ["send"]

    async def test_dot_access_offers_no_synthetic_child(self):
        _, _, rows = _parse(AFTER_SOURCE)
        # Ivy's parser numbers the name from a counter (``send[after1]``, …).
        (synthetic,) = [row for row in rows if row.synthetic]
        action = _row(rows, "send", "action")

        labels = await _labels([_object("idx", [synthetic, action])], "idx.se")

        assert labels == ["send"]

    async def test_a_synthetic_rows_children_are_still_items(self):
        local = IvySymbol(
            name="zq_local",
            kind=SymbolKind.Variable,
            range=(2, 4, 2, 9),
            file_path=FILENAME,
            decl_keyword="local var",
        )
        monitor = _object("init[after2]", [local])
        monitor.synthetic = True

        assert await _labels([monitor], "zq") == ["zq_local"]
        assert "init[after2]" not in await _labels([monitor], "init")

    @pytest.mark.parametrize(
        "count, incomplete",
        [(MAX_COMPLETIONS + 1, True), (MAX_COMPLETIONS, False)],
        ids=["cut", "whole"],
    )
    async def test_a_general_list_is_incomplete_only_when_cut(self, count, incomplete):
        reply = await _reply(_named(count), "zq")

        assert len(reply.items) == MAX_COMPLETIONS
        assert reply.is_incomplete is incomplete

    @pytest.mark.parametrize(
        "count, incomplete",
        [(MAX_COMPLETIONS + 1, True), (MAX_COMPLETIONS, False)],
        ids=["cut", "whole"],
    )
    async def test_a_dot_access_list_is_incomplete_only_when_cut(
        self, count, incomplete
    ):
        reply = await _reply([_object("idx", _named(count))], "idx.zq")

        assert len(reply.items) == MAX_COMPLETIONS
        assert reply.is_incomplete is incomplete

    @pytest.mark.parametrize(
        "count, incomplete",
        [(MAX_COMPLETIONS + 1, True), (MAX_COMPLETIONS, False)],
        ids=["cut", "whole"],
    )
    async def test_an_include_list_is_incomplete_only_when_cut(self, count, incomplete):
        files = [f"/x/zq{i}.ivy" for i in range(count)]

        reply = await _reply([], "include zq", files=files)

        assert len(reply.items) == MAX_COMPLETIONS
        assert reply.is_incomplete is incomplete
