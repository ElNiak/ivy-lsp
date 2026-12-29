"""Tier 2's action node says what the converter's says (engine-landing 411).

A Language Server's Tier 2 writes an action node from Ivy's parse of a
declaration (``AstEnrichmentAdapter.extract_type_info``, then
``AnalysisPipeline.run_tier2``); the converter writes one from the same
declaration's row (``ast_to_symbols``, then ``populate_model_from_symbols``).
Both kinds meet in one model, and hover's model fallback prints whichever it
finds, so they hold the same text: a parameter without Ivy's ``fml:`` prefix,
every return as ``name:sort``, and no sort name on an action, under one tier label,
one id and one line, their keyword's, counted from 1. A type and the action Ivy makes
from a monitor's or an ``implement``'s body stand on the converter's line too: their
own, or the ``instance`` line for a module's copy.

Each case goes through Ivy's real parse: a stand-in declaration does not carry
the prefix Ivy's parser gives a formal's name.
"""

from __future__ import annotations

import dataclasses
import re

import pytest

from ivy_lsp.core.adapters.ast_enrichment_adapter import AstEnrichmentAdapter
from ivy_lsp.core.adapters.null_adapter import NullCompilerAdapter
from ivy_lsp.core.parsing.ast_to_symbols import ast_to_symbols
from ivy_lsp.core.parsing.parser_session import IvyParserWrapper
from ivy_lsp.core.parsing.symbol_to_model import populate_model_from_symbols
from ivy_lsp.core.semantic.analysis_pipeline import AnalysisPipeline
from ivy_lsp.core.semantic.model import SemanticModel
from ivy_lsp.core.semantic.nodes import SymbolNode, TypeNode

pytestmark = pytest.mark.unit

FILENAME = "/x/tier2_action_shape.ivy"
HEAD = "#lang ivy1.7\ntype cid\n"
ONE_RETURN = HEAD + "action send(src:cid, dst:cid) returns (ok:bool)\n"
TWO_RETURNS = HEAD + "action send(src:cid, dst:cid) returns (ok:bool, n:cid)\n"
# Ivy's parser gives this declaration the line of its body's first statement.
A_BODY_BELOW = HEAD + (
    "action send(src:cid, dst:cid) returns (ok:bool) = {\n"
    "    # the first statement stands below a comment\n"
    "    ok := src = dst\n}\n"
)


def _parsed(source):
    """Ivy's parse of *source*, which must succeed."""
    result = IvyParserWrapper().parse(source, FILENAME)
    assert result.success, result.errors
    return result


def _tier2_model(source):
    """The model a Language Server's Tier 2 writes for *source*."""
    result = _parsed(source)
    model = SemanticModel()
    AnalysisPipeline(
        model, IvyParserWrapper(), AstEnrichmentAdapter(), NullCompilerAdapter()
    ).run_tier2(source, FILENAME, parse_result=result, rfc_annotations=[])
    return model


def _converter_model(source):
    """The model the converter writes from the rows of *source*."""
    result = _parsed(source)
    model = SemanticModel()
    rows = ast_to_symbols(result.ast, FILENAME, source)
    populate_model_from_symbols(model, rows, FILENAME, tier_used=1)
    return model


def _send(model):
    """The model's one symbol node named ``send``."""
    nodes = [n for n in model.get_nodes_by_name("send") if isinstance(n, SymbolNode)]
    assert len(nodes) == 1, nodes
    return nodes[0]


@pytest.mark.parametrize(
    ("source", "returns"),
    [
        (ONE_RETURN, "ok:bool"),
        (TWO_RETURNS, "ok:bool, n:cid"),
        (A_BODY_BELOW, "ok:bool"),
    ],
    ids=["one-return", "two-returns", "a-body-below"],
)
def test_tier2s_action_node_holds_the_converters_text(source, returns):
    tier2 = _send(_tier2_model(source))
    converter = _send(_converter_model(source))

    # Ivy's parse made the node, not the lexer tier's rows for a failed parse.
    assert tier2.tier == "tier2"
    assert converter.params == ["src:cid", "dst:cid"]
    assert converter.return_sort == returns
    assert converter.line == HEAD.count("\n") + 1
    assert dataclasses.asdict(tier2) == dataclasses.asdict(converter)


def test_tier2s_module_node_holds_the_converters_text():
    """One row a module, none for the copy an ``instance`` makes of a nested one."""
    source = HEAD + (
        "object o = {\n    module mm = {\n        module nn = {\n"
        "            action low\n        }\n    }\n    instance bar : mm\n}\n"
    )

    def modules(model):
        nodes = [n for n in model.get_nodes_by_type(SymbolNode) if n.kind == "module"]
        return {n.qualified_name: dataclasses.asdict(n) for n in nodes}

    tier2, converter = modules(_tier2_model(source)), modules(_converter_model(source))
    assert list(tier2) == ["o.mm"]
    assert tier2["o.mm"] == converter["o.mm"]
    [node] = [n for n in _tier2_model(source).get_nodes_by_name("mm")]
    # ``object o`` opens on the line after the head, the module on the next.
    assert node.line == HEAD.count("\n") + 2


TYPES_AND_BODIES = HEAD + (
    "type kind = {up, down}\n"
    "individual y : cid\n"
    "action send(x:cid)\n"
    "before send {\n"
    "    # the first statement stands below a comment\n"
    "    assume x = x\n}\n"
    "around send {\n    y := x;\n    ...\n    y := x\n}\n"
    "implement send {\n    y := x\n}\n"
    "after init {\n}\n"
    "object o = {\n    type u\n    action low(x:cid)\n"
    "    after low {\n        y := x\n    }\n}\n"
    "module m = {\n    type v\n    action deep\n"
    "    before deep {\n        assume true\n    }\n}\n"
    "instance i : m\n"
    "instance j : m\n"
)


def test_a_type_and_the_action_of_a_body_stand_on_the_converters_line():
    """Each on its own line, and a module copy's on its ``instance`` line."""

    def lines(model):
        nodes = model.get_nodes_by_type(TypeNode) + [
            n for n in model.get_nodes_by_type(SymbolNode) if "[" in n.name
        ]
        # Ivy numbers the bodies through every parse of the process.
        return sorted((re.sub(r"\d+\]", "]", n.qualified_name), n.line) for n in nodes)

    text = TYPES_AND_BODIES.splitlines()

    def at(line):
        return text.index(line) + 1

    tier2 = lines(_tier2_model(TYPES_AND_BODIES))
    assert tier2 == lines(_converter_model(TYPES_AND_BODIES))
    assert tier2 == sorted(
        [
            ("cid", at("type cid")),
            ("kind", at("type kind = {up, down}")),
            ("send[before]", at("before send {")),
            ("send[before]", at("around send {")),
            ("send[after]", at("around send {")),
            ("send[implement]", at("implement send {")),
            ("init[after]", at("after init {")),
            ("o.u", at("    type u")),
            ("o.low[after]", at("    after low {")),
            ("i.v", at("instance i : m")),
            ("i.deep[before]", at("instance i : m")),
            ("j.v", at("instance j : m")),
            ("j.deep[before]", at("instance j : m")),
        ]
    )
