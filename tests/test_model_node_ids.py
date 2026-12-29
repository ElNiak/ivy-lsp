"""Every declaration row keeps its own semantic-model node.

A model node's id is ``<file>:<line>:<qualified name>:<class>``, the class word
``symbol`` for a symbol node and ``type`` for a type node, so two rows with one name
on one line never share a node: an instance and the type its module declares as
``this``, or two members of one module instance, which Ivy's parser places on the
instance's line. A node replaced under its id, by ``add_node`` or by ``merge_from``,
leaves no entry behind in the by-type index or the name index.

The readers that list a name's nodes list each place once: definition's model
fallback returns one location per file and line, and the shadow-declaration check
emits each identical warning once. The model's hover shows a symbol's signature and
then the facts of the instance's own type, and a call-hierarchy item is never named
from a node's id.
"""

import os
from unittest.mock import MagicMock

import pytest
from lsprotocol import types as lsp
from lsprotocol.types import SymbolKind

from ivy_lsp.core.adapters.ast_enrichment_adapter import AstEnrichmentAdapter
from ivy_lsp.core.adapters.null_adapter import NullCompilerAdapter
from ivy_lsp.core.parsing.ast_to_symbols import ast_to_symbols
from ivy_lsp.core.parsing.parser_session import IvyParserWrapper
from ivy_lsp.core.parsing.symbol_to_model import populate_model_from_symbols
from ivy_lsp.core.parsing.symbols import IvySymbol
from ivy_lsp.core.semantic.analysis_pipeline import AnalysisPipeline
from ivy_lsp.core.semantic.edges import SemanticEdgeType
from ivy_lsp.core.semantic.model import SemanticModel
from ivy_lsp.core.semantic.nodes import MonitorNode, SymbolNode, TypeNode
from ivy_lsp.lsp.diagnostics.compute import compute_semantic_diagnostics
from ivy_lsp.lsp.navigation.call_hierarchy import get_incoming_calls, get_outgoing_calls
from ivy_lsp.lsp.navigation.definition import goto_definition
from ivy_lsp.lsp.navigation.hover import get_hover_info

pytestmark = pytest.mark.unit

HEAD = "#lang ivy1.7\ntype t\n"
FILENAME = "model_node_ids.ivy"
SHADOW = "ivy.include.shadowDeclaration"

SEQ = "module seq = {\n    type this\n}\n"
INSTANCE_OF_SEQ = SEQ + "instance idx : seq\n"
TWO_INSTANCES = (
    "module seq = {\n    type this\n    type t\n    isolate iso = {\n    }\n}\n"
    "module arrm = {\n    instance idx : seq\n    instance arr : seq\n}\n"
    "instance pingd : arrm\n"
)
TWO_OPENS = (
    "module udp = {\n    action open(x:t)\n    object impl = {\n"
    "        action open(x:t)\n    }\n}\ninstance net : udp\n"
)
TWO_IMPLS = (
    "module m = {\n    object impl = {\n        object impl = {\n        }\n    }\n}\n"
    "instance c : m\n"
)
AN_INDIVIDUAL_OF_THE_TYPES_NAME = (
    "module ep = {\n    type this\n    individual clients : t\n}\n"
    "instance clients : ep\n"
)
# One ``action open`` each. Where it has a body, Ivy's parser gives the declaration
# the line of the body's first statement, not that of the keyword.
OPENS = [
    pytest.param("action open(x:t)\n", id="no-body"),
    pytest.param("action open(x:t) = {\n    y := x\n}\n", id="a-body-below"),
    pytest.param(
        "action open(x:t) = {\n    # note\n\n    # note\n    y := x\n}\n",
        id="comments-before-the-body",
    ),
    pytest.param("action open(x:t) =\n{\n    y := x\n}\n", id="a-brace-below"),
    pytest.param(
        "object o = {\n    action open(x:t) = {\n        y := x\n    }\n}\n",
        id="an-objects-member",
    ),
]
DOTTED = SEQ + "object foo = {\n    instance idx : seq\n}\naction a(x:foo.idx)\n"


def _rows(body):
    source = HEAD + body
    result = IvyParserWrapper().parse(source, FILENAME)
    assert result.success, f"Parse failed: {result.errors}"
    return ast_to_symbols(result.ast, FILENAME, source)


def _model(body, path=FILENAME, model=None):
    model = model if model is not None else SemanticModel()
    populate_model_from_symbols(model, _rows(body), path, tier_used=1)
    return model


def _live_nodes(model):
    """The nodes the model holds, once each: by-type entries their id still names."""
    return [
        node
        for cls in (SymbolNode, TypeNode)
        for node in model.get_nodes_by_type(cls)
        if model.get_node(node.id) is node
    ]


# -- The id -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("body", "line", "nodes"),
    [
        pytest.param(
            INSTANCE_OF_SEQ,
            6,
            [("idx", SymbolNode), ("idx.idx", TypeNode)],
            id="an-instance-and-its-own-type",
        ),
        pytest.param(
            TWO_INSTANCES,
            13,
            [("pingd.idx", SymbolNode), ("pingd.idx.idx", TypeNode)],
            id="an-object-and-a-type",
        ),
        pytest.param(
            TWO_INSTANCES,
            13,
            [("pingd.idx.t", TypeNode), ("pingd.arr.t", TypeNode)],
            id="two-types",
        ),
        pytest.param(
            TWO_INSTANCES,
            13,
            [("pingd.idx.iso", SymbolNode), ("pingd.arr.iso", SymbolNode)],
            id="two-objects-of-two-instances",
        ),
        pytest.param(
            TWO_IMPLS,
            9,
            [("c.impl", SymbolNode), ("c.impl.impl", SymbolNode)],
            id="an-object-inside-an-object-of-its-name",
        ),
        pytest.param(
            TWO_OPENS,
            # The `instance net : udp` line, as Ivy places both copies (engine-landing
            # 416; before it, the module's first `action open` line, 4).
            9,
            [("net.open", SymbolNode), ("net.impl.open", SymbolNode)],
            id="two-actions",
        ),
        pytest.param(
            AN_INDIVIDUAL_OF_THE_TYPES_NAME,
            7,
            [
                ("clients", SymbolNode),
                ("clients.clients", TypeNode),
                ("clients.clients", SymbolNode),
            ],
            id="a-type-and-an-individual-of-one-qualified-name",
        ),
    ],
)
def test_rows_of_one_name_on_one_line_keep_a_node_each(body, line, nodes):
    model = _model(body)
    for qualified_name, cls in nodes:
        word = "type" if cls is TypeNode else "symbol"
        node = model.get_node(f"{FILENAME}:{line}:{qualified_name}:{word}")
        assert isinstance(node, cls), (qualified_name, word, node)
        assert node.qualified_name == qualified_name
        assert node.line == line


@pytest.mark.parametrize(
    "body",
    [
        INSTANCE_OF_SEQ,
        TWO_INSTANCES,
        TWO_IMPLS,
        TWO_OPENS,
        AN_INDIVIDUAL_OF_THE_TYPES_NAME,
    ],
)
def test_every_row_that_makes_a_node_keeps_it(body):
    model = SemanticModel()
    made = populate_model_from_symbols(model, _rows(body), FILENAME, tier_used=1)
    assert len(_live_nodes(model)) == made
    assert (
        len(model.get_nodes_by_type(SymbolNode))
        + len(model.get_nodes_by_type(TypeNode))
        == made
    )


def _tier2_model(body, path=FILENAME, model=None):
    """The model with the nodes a Language Server's Tier 2 writes for *body*."""
    model = model if model is not None else SemanticModel()
    source = HEAD + body
    result = IvyParserWrapper().parse(source, path)
    assert result.success, f"Parse failed: {result.errors}"
    AnalysisPipeline(
        model, IvyParserWrapper(), AstEnrichmentAdapter(), NullCompilerAdapter()
    ).run_tier2(source, path, parse_result=result, rfc_annotations=[])
    return model


def _open_line(body):
    """The line of *body*'s ``action open`` below HEAD, counted from 0."""
    [line] = [
        i for i, text in enumerate((HEAD + body).splitlines()) if "action open" in text
    ]
    return line


@pytest.mark.parametrize("body", OPENS)
def test_tier2_and_the_converter_place_a_declaration_on_one_line(body):
    """Both producers give a node its keyword's line, counted from 1."""
    body += "module m = {\n    action low\n}\n"
    module_line = (HEAD + body).splitlines().index("module m = {") + 1

    def lines(model):
        nodes = model.get_nodes_by_type(SymbolNode)
        return {n.name: n.line for n in nodes if n.kind in ("action", "module")}

    tier2 = _tier2_model(body)
    assert lines(tier2) == lines(_model(body))
    assert lines(tier2) == {"open": _open_line(body) + 1, "m": module_line}
    for node in tier2.get_nodes_by_type(SymbolNode):
        assert node.id == f"{FILENAME}:{node.line}:{node.qualified_name}:symbol"


def test_tier2_keeps_a_node_for_each_copy_on_one_instance_line():
    """Two copies of a module below one ``instance`` line share a line and a name."""
    body = (
        "module n = {\n    type v\n    action deep\n}\n"
        "module m = {\n    instance k1 : n\n    instance k2 : n\n}\n"
        "instance i : m\n"
    )

    def copies(model):
        return sorted(n.id for n in _live_nodes(model) if n.name in ("v", "deep"))

    line = (HEAD + body).splitlines().index("instance i : m") + 1
    tier2 = copies(_tier2_model(body))
    assert tier2 == copies(_model(body))
    assert tier2 == [
        f"{FILENAME}:{line}:i.k1.deep:symbol",
        f"{FILENAME}:{line}:i.k1.v:type",
        f"{FILENAME}:{line}:i.k2.deep:symbol",
        f"{FILENAME}:{line}:i.k2.v:type",
    ]


def test_a_row_read_by_its_detail_takes_the_same_id():
    """A row with no declaration keyword converts by its detail, under the same id."""
    row = IvySymbol(
        name="c",
        kind=SymbolKind.Class,
        range=(4, 0, 4, 20),
        file_path=FILENAME,
        children=[
            IvySymbol(
                name="c",
                kind=SymbolKind.Variable,
                range=(4, 0, 4, 20),
                detail=": t",
                file_path=FILENAME,
            )
        ],
    )
    model = SemanticModel()
    assert populate_model_from_symbols(model, [row], FILENAME, tier_used=1) == 2
    assert isinstance(model.get_node(f"{FILENAME}:5:c:type"), TypeNode)
    assert isinstance(model.get_node(f"{FILENAME}:5:c.c:symbol"), SymbolNode)


def test_a_nested_row_read_by_its_detail_takes_its_qualified_name():
    """Rows with no keyword inside an object take the object's prefix in their ids."""
    row = IvySymbol(
        name="o",
        kind=SymbolKind.Module,
        range=(4, 0, 4, 20),
        file_path=FILENAME,
        children=[
            IvySymbol(
                name="c", kind=SymbolKind.Class, range=(4, 0, 4, 20), file_path=FILENAME
            ),
            IvySymbol(
                name="c",
                kind=SymbolKind.Variable,
                range=(4, 0, 4, 20),
                detail=": t",
                file_path=FILENAME,
            ),
        ],
    )
    model = SemanticModel()
    assert populate_model_from_symbols(model, [row], FILENAME, tier_used=1) == 3
    assert sorted(node.id for node in _live_nodes(model)) == sorted(
        [f"{FILENAME}:5:o:symbol", f"{FILENAME}:5:o.c:type", f"{FILENAME}:5:o.c:symbol"]
    )
    assert isinstance(model.get_node(f"{FILENAME}:5:o.c:type"), TypeNode)
    assert isinstance(model.get_node(f"{FILENAME}:5:o.c:symbol"), SymbolNode)


# -- A replaced node ----------------------------------------------------------


def _symbol(node_id, name="a", file="x.ivy", line=1):
    return SymbolNode(
        id=node_id, name=name, qualified_name=name, kind="action", file=file, line=line
    )


def _type(node_id, name="a", file="x.ivy", line=1):
    return TypeNode(id=node_id, name=name, qualified_name=name, file=file, line=line)


class TestAReplacedNode:
    """A node replaced under its id leaves no entry of the old one behind."""

    def test_add_node_of_the_other_class_leaves_no_by_type_entry(self):
        model = SemanticModel()
        model.add_node(_symbol("x.ivy:1:a"))
        new = _type("x.ivy:1:a")
        model.add_node(new)
        assert model.get_nodes_by_type(SymbolNode) == []
        assert model.get_nodes_by_type(TypeNode) == [new]

    def test_merge_from_a_node_of_the_other_class_leaves_no_by_type_entry(self):
        model = SemanticModel()
        model.add_node(_symbol("x.ivy:1:a"))
        other = SemanticModel()
        new = _type("x.ivy:1:a")
        other.add_node(new)
        model.merge_from(other)
        assert model.get_nodes_by_type(SymbolNode) == []
        assert model.get_nodes_by_type(TypeNode) == [new]

    def test_merge_from_a_renamed_node_leaves_no_entry_under_the_old_name(self):
        model = SemanticModel()
        model.add_node(_symbol("x.ivy:1:a", name="a"))
        other = SemanticModel()
        new = _symbol("x.ivy:1:a", name="b")
        other.add_node(new)
        model.merge_from(other)
        assert model.get_nodes_by_name("a") == []
        assert model.get_nodes_by_name("b") == [new]


# -- Hover --------------------------------------------------------------------


def _fallback_hover(body, word, line, model=None, scope=(), reading=_model):
    """The hover the model answers when no row of the indexer's does.

    *scope* is the files besides FILENAME in its file scope, and *reading* makes
    FILENAME's nodes.
    """
    path = os.path.abspath(FILENAME)
    model = reading(body, path, model)
    indexer = MagicMock()
    indexer.lookup_symbol.return_value = []
    indexer.get_scope_files_for_file.return_value = set(scope)
    source_lines = (HEAD + body).splitlines()
    column = source_lines[line].index(word)
    hover = get_hover_info(
        indexer,
        path,
        lsp.Position(line=line, character=column),
        source_lines,
        semantic_model=model,
    )
    assert hover is not None
    return hover.contents.value


class TestHoverShowsTheInstancesOwnType:
    """After an instance's signature, the model's hover shows its own type."""

    def test_an_instance_then_its_type(self):
        value = _fallback_hover(INSTANCE_OF_SEQ, "idx", 5)
        assert "instance idx\n" in value
        assert "type idx.idx\n" in value
        assert value.index("instance idx\n") < value.index("type idx.idx\n")

    def test_the_own_type_at_the_instances_place_adds_no_defined_in_line(self):
        value = _fallback_hover(INSTANCE_OF_SEQ, "idx", 5)
        assert value.count("*Defined in:") == 1

    @staticmethod
    def _other_clients():
        model = SemanticModel()
        model.add_node(
            TypeNode(
                id="/elsewhere.ivy:3:other.clients:type",
                name="clients",
                qualified_name="other.clients",
                file="/elsewhere.ivy",
                line=3,
            )
        )
        return model

    def test_another_files_type_of_the_name_shows_its_own_place(self):
        """With no own type, the first type of the name in the file scope follows."""
        value = _fallback_hover(
            "individual clients : t\n",
            "clients",
            2,
            self._other_clients(),
            scope=("/elsewhere.ivy",),
        )
        symbol = value.index("individual clients : t\n")
        other_type = value.index("type other.clients\n")
        other_place = value.index("*Defined in: elsewhere.ivy:3*")
        assert symbol < other_type < other_place
        assert value.count("*Defined in:") == 2

    def test_a_type_of_the_name_outside_the_file_scope_is_not_shown(self):
        """One rule for every step: no type outside the file scope (392)."""
        value = _fallback_hover(
            "individual clients : t\n", "clients", 2, self._other_clients()
        )
        assert "type other.clients" not in value
        assert value.count("*Defined in:") == 1

    def test_the_own_type_before_another_type_of_its_name(self):
        model = SemanticModel()
        model.add_node(
            TypeNode(
                id="/elsewhere.ivy:3:other.idx:type",
                name="idx",
                qualified_name="other.idx",
                file="/elsewhere.ivy",
                line=3,
            )
        )
        value = _fallback_hover(INSTANCE_OF_SEQ, "idx", 5, model)
        assert "type idx.idx\n" in value
        assert "type other.idx" not in value

    def test_a_dotted_word_shows_its_instances_own_type(self):
        value = _fallback_hover(DOTTED, "foo.idx", 8)
        assert "instance foo.idx\n" in value
        assert "type foo.idx.idx\n" in value
        assert value.index("instance foo.idx\n") < value.index("type foo.idx.idx\n")


@pytest.mark.parametrize("body", OPENS)
def test_a_tier2_nodes_hover_names_the_line_an_editor_shows(body):
    line = _open_line(body)
    value = _fallback_hover(body, "open", line, reading=_tier2_model)
    assert f"*Defined in: model_node_ids.ivy:{line + 1}*" in value


def test_a_tier2_types_hover_names_the_line_an_editor_shows():
    value = _fallback_hover(
        "individual y : t\ntype kind = {up, down}\n", "kind", 3, reading=_tier2_model
    )
    assert "*Defined in: model_node_ids.ivy:4*" in value


# -- Definition -------------------------------------------------------------


class _NoRows:
    """An indexer with no row for any word, so definition asks the model.

    The model's nodes lie in /ws/a.ivy, in /ws/b.ivy's file scope.
    """

    def lookup_symbol(self, word):
        return []

    def get_scope_files_for_file(self, filepath):
        return {"/ws/a.ivy", "/ws/b.ivy"}


def _definition(model, word, line_text):
    lines = ["#lang ivy1.7", "", line_text]
    return goto_definition(
        _NoRows(),
        "/ws/b.ivy",
        lsp.Position(line=2, character=line_text.index(word)),
        lines,
        semantic_model=model,
    )


class TestDefinitionListsEachPlaceOnce:
    """Two nodes of one name at one file and line are one definition."""

    def test_two_nodes_at_one_place_give_one_location(self):
        model = SemanticModel()
        path = "/ws/a.ivy"
        model.add_node(
            SymbolNode(
                id=f"{path}:6:idx:symbol",
                name="idx",
                qualified_name="idx",
                kind="instance",
                file=path,
                line=6,
            )
        )
        model.add_node(
            TypeNode(
                id=f"{path}:6:idx.idx:type",
                name="idx",
                qualified_name="idx.idx",
                file=path,
                line=6,
            )
        )
        location = _definition(model, "idx", "action a(x:idx)")
        assert isinstance(location, lsp.Location), location
        assert location.range.start.line == 5

    @pytest.mark.parametrize("reading", [_model, _tier2_model])
    @pytest.mark.parametrize("body", OPENS)
    def test_a_node_of_either_producer_gives_its_declarations_line(self, body, reading):
        model = reading(body, "/ws/a.ivy")
        location = _definition(model, "open", "call open(y)")
        assert isinstance(location, lsp.Location), location
        assert location.range.start.line == _open_line(body)

    @pytest.mark.parametrize("reading", [_model, _tier2_model])
    def test_a_type_of_either_producer_gives_its_declarations_line(self, reading):
        model = reading("individual y : t\ntype kind = {up, down}\n", "/ws/a.ivy")
        location = _definition(model, "kind", "action a(x:kind)")
        assert isinstance(location, lsp.Location), location
        assert location.range.start.line == 3

    def test_an_instance_and_its_own_type_give_one_location(self):
        path = "/ws/a.ivy"
        model = _model(INSTANCE_OF_SEQ, path)
        location = _definition(model, "idx", "action a(x:idx)")
        assert isinstance(location, lsp.Location), location
        assert location.range.start.line == 5


# -- The shadow-declaration check ---------------------------------------------


LOCAL = "/ws/protocol-testing/minip/minip_stack/a.ivy"
OTHER = "/ws/protocol-testing/minip/minip_stack/b.ivy"


def _shadow_warnings(model):
    source = "#lang ivy1.7\n" + "\n" * 8 + "action open(x:t)\n"
    diags = compute_semantic_diagnostics(model, LOCAL, source)
    return [d for d in diags if d.code == SHADOW]


def _open(node_id, qualified_name, file, line):
    return SymbolNode(
        id=node_id,
        name="open",
        qualified_name=qualified_name,
        kind="action",
        file=file,
        line=line,
    )


class TestTheShadowCheckWarnsOncePerPlace:
    """Two same-kind nodes of one name on one line draw one identical warning once."""

    def test_two_nodes_on_one_line_draw_one_warning(self):
        model = SemanticModel()
        model.add_node(_open(f"{LOCAL}:4:net.open:symbol", "net.open", LOCAL, 4))
        model.add_node(
            _open(f"{LOCAL}:4:net.impl.open:symbol", "net.impl.open", LOCAL, 4)
        )
        model.add_node(_open(f"{OTHER}:9:open:symbol", "open", OTHER, 9))
        warnings = _shadow_warnings(model)
        assert [w.message for w in warnings] == [
            "'open' shadows a declaration in 'b.ivy' (line 9)."
        ]

    def test_two_local_lines_still_draw_a_warning_each(self):
        model = SemanticModel()
        model.add_node(_open(f"{LOCAL}:4:net.open:symbol", "net.open", LOCAL, 4))
        model.add_node(_open(f"{LOCAL}:7:y.open:symbol", "y.open", LOCAL, 7))
        model.add_node(_open(f"{OTHER}:9:open:symbol", "open", OTHER, 9))
        assert sorted(w.line for w in _shadow_warnings(model)) == [3, 6]

    def test_a_repeated_warning_does_not_move_on_to_another_declaration(self):
        """A local node whose warning was already emitted warns against nothing else."""
        model = SemanticModel()
        model.add_node(_open(f"{LOCAL}:4:net.open:symbol", "net.open", LOCAL, 4))
        model.add_node(
            _open(f"{LOCAL}:4:net.impl.open:symbol", "net.impl.open", LOCAL, 4)
        )
        model.add_node(_open(f"{OTHER}:9:open:symbol", "open", OTHER, 9))
        model.add_node(_open(f"{OTHER}:12:z.open:symbol", "z.open", OTHER, 12))
        assert len(_shadow_warnings(model)) == 1

    @pytest.mark.parametrize("local", [_model, _tier2_model])
    @pytest.mark.parametrize("other", [_model, _tier2_model])
    @pytest.mark.parametrize("body", OPENS)
    def test_the_hint_marks_and_names_the_declarations_own_lines(
        self, body, local, other
    ):
        """Whichever producer made the two nodes, on an ``action`` line each."""
        line = _open_line(body)
        model = local(body, LOCAL)
        other("\n\n\n" + body, OTHER, model)
        [hint] = [
            d
            for d in compute_semantic_diagnostics(model, LOCAL, HEAD + body)
            if d.code == SHADOW and "'open'" in d.message
        ]
        # The other file's text stands three lines further down.
        assert hint.message == (
            f"'open' shadows a declaration in 'b.ivy' (line {line + 4})."
        )
        assert (hint.line, hint.end_line) == (line, line)
        assert hint.end_character == len((HEAD + body).splitlines()[line])
        assert [(r.file, r.line) for r in hint.related] == [(OTHER, line + 3)]

    def test_a_module_instances_two_actions_draw_one_warning(self):
        model = _model(TWO_OPENS, LOCAL)
        model.add_node(_open(f"{OTHER}:9:open:symbol", "open", OTHER, 9))
        assert len(_shadow_warnings(model)) == 1


# -- Call hierarchy -----------------------------------------------------------


class _NoFiles:
    """An indexer with no file and no row: the regular-expression scan finds nothing."""

    class resolver:  # noqa: N801 - the attribute name the scan reads
        @staticmethod
        def find_all_ivy_files():
            return []

    def lookup_symbol(self, word):
        return []

    def get_symbols(self, path):
        return []


def test_a_nameless_node_gives_no_call_hierarchy_item():
    """A call-hierarchy item takes its node's name, never a part of the node's id."""
    path = "/ws/a.ivy"
    model = SemanticModel()
    send = _symbol(f"{path}:3:send:symbol", name="send", file=path, line=3)
    watch = MonitorNode(
        id=f"{path}:5:watch", action_name="send", mixin_kind="after", file=path, line=5
    )
    model.add_node(send)
    model.add_node(watch)
    model.add_edge(watch.id, SemanticEdgeType.CALLS, send.id)
    assert get_incoming_calls(_NoFiles(), "send", path, model=model) == []


@pytest.mark.parametrize("reading", [_model, _tier2_model])
def test_a_call_hierarchy_finds_and_places_an_action_by_its_keywords_line(reading):
    """Of two actions of one name, the item's line picks one, and an item has it."""
    path = "/ws/a.ivy"
    body = "".join(
        f"object {name} = {{\n    action open(x:t) = {{\n        y := x\n    }}\n}}\n"
        for name in ("o", "p")
    )
    lines = {"call_o_open": 3, "call_p_open": 8}
    model = reading(body, path)
    for node in model.get_nodes_by_name("open"):
        name = "call_" + node.qualified_name.replace(".", "_")
        caller = _symbol(f"/ws/b.ivy:1:{name}", name=name)
        model.add_node(caller)
        model.add_edge(caller.id, SemanticEdgeType.CALLS, node.id)

    for name, line in lines.items():
        [call] = get_incoming_calls(
            _NoFiles(), "open", path, model=model, start_line=line
        )
        assert call.from_.name == name
        [call] = get_outgoing_calls(_NoFiles(), name, "", model=model)
        assert call.to.range.start.line == line
