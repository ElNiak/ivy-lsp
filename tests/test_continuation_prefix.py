"""An action or a module declared inside a continuation object keeps its whole name.

Ivy's parser declares no object for a ``...`` continuation (``create_object``),
so the module around it never defines the inner object's name and the outer
instantiation leaves its members unprefixed: in a file that never defines
``frame`` and ``frame.ack`` plainly, ``object frame = { ... object ack = { ...
action handle`` parses as ``ack.handle``. The engine's three readers of Ivy's
syntax tree (the symbol rows, Tier 2's action nodes and the requirement
extractor) put back the enclosing objects' names from the lexer's object
scopes, and never double a prefix the parse kept.

The lexer tier, which reads a file Ivy's parser cannot, names a ``direct``
requirement's action by its object scopes, and a monitor's target by the
nearest scope whose name the file declares, as Ivy resolves it, leaving a name
no scope declares as written.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import List, Set, Tuple

import pytest

from ivy_lsp.core.adapters.ast_enrichment_adapter import AstEnrichmentAdapter
from ivy_lsp.core.analysis.lexer_requirement_extractor import extract_requirements_lexer
from ivy_lsp.core.analysis.requirement_extractor import extract_requirements_full
from ivy_lsp.core.parsing.ast_to_symbols import ast_to_symbols
from ivy_lsp.core.parsing.parser_session import IvyParserWrapper
from ivy_lsp.core.parsing.symbols import iter_qualified_rows
from ivy_lsp.core.patterns import MIXER_NAME_RE

PATH = "/ws/protocol-testing/p/p_stack/shapes.ivy"
HEAD = "#lang ivy1.7\n\n"
MONITOR = "        before handle {\n            require true\n        }\n"
NESTED = "        action handle = {\n            require true\n        }\n" + MONITOR

# Each nesting shape, and the qualified name its action and monitor target keep.
SHAPES = {
    "both_continuations": (
        "object frame = { ...\n    object ack = { ...\n" + NESTED + "    }\n}\n",
        "frame.ack.handle",
    ),
    "continuation_outside_plain_inside": (
        "object frame = { ...\n    object ack = {\n" + NESTED + "    }\n}\n",
        "frame.ack.handle",
    ),
    "plain_outside_continuation_inside": (
        "object frame = {\n    object ack = { ...\n" + NESTED + "    }\n}\n",
        "frame.ack.handle",
    ),
    "both_plain": (
        "object frame = {\n    object ack = {\n" + NESTED + "    }\n}\n",
        "frame.ack.handle",
    ),
    "three_continuations": (
        "object a = { ...\n    object b = { ...\n        object frame = { ...\n"
        "            action handle = {\n                require true\n            }\n"
        "        }\n    }\n}\n",
        "a.b.frame.handle",
    ),
    "one_continuation": (
        "object tls = { ...\n    action handle = {\n        require true\n    }\n"
        "    before handle {\n        require true\n    }\n}\n",
        "tls.handle",
    ),
    "defined_then_continued": (
        "object frame = {\n    object ack = {\n        action other = {}\n    }\n}\n"
        "object frame = { ...\n    object ack = { ...\n" + NESTED + "    }\n}\n",
        "frame.ack.handle",
    ),
}


def _parsed(body: str):
    source = HEAD + body
    result = IvyParserWrapper().parse(source, PATH)
    assert result.success, result.errors
    return result.ast, source


def _row_names(body: str) -> Set[str]:
    """The qualified names of the action rows: declarations and generated bodies."""
    ast, source = _parsed(body)
    return {
        qname
        for qname, row in iter_qualified_rows(ast_to_symbols(ast, PATH, source))
        if row.decl_keyword in ("action", "before") or MIXER_NAME_RE.match(row.name)
    }


def _tier2_names(body: str) -> Set[str]:
    ast, source = _parsed(body)
    return {
        ta.qualified_name
        for ta in AstEnrichmentAdapter().extract_type_info(ast, PATH, source)
        if ta.sort_name == "action"
    }


def _targets(body: str) -> Set[Tuple[str, str]]:
    ast, source = _parsed(body)
    requirements, _writes = extract_requirements_full(ast, PATH, source)
    return {(r.mixin_kind, r.monitor_action) for r in requirements}


def _without_label(name: str) -> str:
    match = MIXER_NAME_RE.match(name)
    return match.group(1) if match else name


@pytest.mark.unit
class TestEveryReaderOfIvysTreeKeepsTheQualifiedName:
    @pytest.mark.parametrize("shape", SHAPES, ids=list(SHAPES))
    def test_the_symbol_rows(self, shape):
        body, full = SHAPES[shape]

        names = _row_names(body)

        assert full in names
        assert {_without_label(n) for n in names} <= {full, "frame.ack.other"}

    @pytest.mark.parametrize("shape", SHAPES, ids=list(SHAPES))
    def test_tier_twos_action_nodes(self, shape):
        body, full = SHAPES[shape]

        names = _tier2_names(body)

        assert full in names
        assert {_without_label(n) for n in names} <= {full, "frame.ack.other"}

    @pytest.mark.parametrize("shape", SHAPES, ids=list(SHAPES))
    def test_the_requirement_extractor(self, shape):
        body, full = SHAPES[shape]

        targets = _targets(body)

        assert ("direct", full) in targets
        assert {name for _kind, name in targets} == {full}

    def test_a_monitor_on_another_objects_action_keeps_that_name(self):
        body = (
            "object other = {\n    action go = {}\n}\n"
            "object frame = { ...\n    object ack = { ...\n"
            "        before other.go {\n            require true\n        }\n"
            "    }\n}\n"
        )

        assert _targets(body) == {("before", "other.go")}

    def test_a_global_action_monitored_from_inside_an_object_keeps_its_name(self):
        body = (
            "action ping = {}\n"
            "object frame = { ...\n    object ack = { ...\n"
            "        before ping {\n            require true\n        }\n"
            "    }\n}\n"
        )

        assert _targets(body) == {("before", "ping")}


def _in_objects(outer: str, inner: str, body: str) -> str:
    return (
        f"object frame = {{{outer}\n    object ack = {{{inner}\n"
        "        action handle = {}\n"
        f"        module mm(act) = {{\n{body}        }}\n    }}\n}}\n"
    )


def _monitor(target: str) -> str:
    return (
        f"            before {target} {{\n"
        "                require true\n            }\n"
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("outer", "inner"),
    [(" ...", " ..."), (" ...", ""), ("", " ..."), ("", "")],
    ids=["both continue", "the outer continues", "the inner continues", "neither"],
)
class TestAModuleKeepsTheQualifiedNameToo:
    def test_in_its_row_and_in_its_node(self, outer, inner):
        source = _in_objects(outer, inner, "            action go = {}\n")
        ast, text = _parsed(source)

        rows = iter_qualified_rows(ast_to_symbols(ast, PATH, text))
        assert [name for name, row in rows if row.decl_keyword == "module"] == [
            "frame.ack.mm"
        ]
        nodes = AstEnrichmentAdapter().extract_type_info(ast, PATH, text)
        assert [
            (node.name, node.qualified_name, node.line)
            for node in nodes
            if node.sort_name == "module"
        ] == [("mm", "frame.ack.mm", 5)]

    @pytest.mark.parametrize(
        ("target", "full"),
        [
            ("go", "frame.ack.mm.go"),
            ("act", "frame.ack.mm.act"),
            ("handle", "frame.ack.handle"),
            ("top", "top"),
        ],
    )
    def test_in_the_targets_of_its_monitors(self, outer, inner, target, full):
        body = "            action go = {}\n" + _monitor(target)
        source = "action top = {}\n" + _in_objects(outer, inner, body)

        assert _targets(source) == {("before", full)}
        assert _lexer_targets(source) == [("before", full)]

    def test_in_the_names_of_a_module_inside_it(self, outer, inner):
        body = (
            "            module deep = {\n"
            "                action go = {\n                    require true\n"
            "                }\n            }\n"
        )
        source = _in_objects(outer, inner, body)

        assert _targets(source) == {("direct", "frame.ack.mm.deep.go")}
        assert _lexer_targets(source) == [("direct", "frame.ack.mm.deep.go")]


def _lexer_targets(source: str) -> List[Tuple[str, str]]:
    requirements, _writes = extract_requirements_lexer(HEAD + source, PATH)
    return sorted({(r.mixin_kind, r.monitor_action) for r in requirements})


@pytest.mark.unit
class TestTheLexerTierNamesByItsScopes:
    def test_a_direct_requirement_is_named_by_every_enclosing_object(self):
        source = (
            "object frame = { ...\n    object ack = { ...\n"
            "        action handle = {\n            require true\n        }\n"
            "    }\n}\n"
        )

        assert _lexer_targets(source) == [("direct", "frame.ack.handle")]

    def test_a_monitor_reads_the_innermost_scope_that_declares_its_target(self):
        source = (
            "object msg = {\n"
            "    action handle = {\n        require true\n    }\n"
            "    before handle {\n        require true\n    }\n"
            "}\n"
        )

        assert _lexer_targets(source) == [
            ("before", "msg.handle"),
            ("direct", "msg.handle"),
        ]

    def test_a_monitor_reads_an_outer_scope_when_the_inner_one_lacks_the_name(self):
        source = (
            "object a = {\n"
            "    action x = {}\n"
            "    object b = {\n        before x {\n            require true\n"
            "        }\n    }\n"
            "}\n"
        )

        assert _lexer_targets(source) == [("before", "a.x")]

    def test_a_monitor_on_a_name_no_scope_declares_keeps_it_as_written(self):
        source = (
            "object msg = {\n"
            "    before coap_message_event {\n        require true\n    }\n"
            "}\n"
            "before outer_act {\n    require true\n}\n"
        )

        assert _lexer_targets(source) == [
            ("before", "coap_message_event"),
            ("before", "outer_act"),
        ]

    def test_a_module_body_is_named_by_its_module(self):
        source = (
            "module m = {\n" "    action step = {\n        require true\n    }\n" "}\n"
        )

        assert _lexer_targets(source) == [("direct", "m.step")]


@pytest.mark.unit
class TestTheStoredFormat:
    def test_the_format_names_the_repaired_rows(self):
        from ivy_lsp.lsp.index_builder import INDEX_FORMAT_VERSION

        assert INDEX_FORMAT_VERSION >= 21

    def test_an_index_stored_at_20_is_refused_before_its_pickles_are_read(
        self, tmp_path: Path, monkeypatch
    ):
        from ivy_lsp.core.workspace.context import WorkspaceContext

        marker = {
            "version": 3,
            "workspace_layers": [
                {"id": "default", "include_paths": ["protocol-testing"]}
            ],
        }
        (tmp_path / ".ivyworkspace").write_text(json.dumps(marker))
        monkeypatch.delenv("IVY_WORKSPACE_ROOT", raising=False)
        home = tmp_path / "protocol-testing" / "bgp"
        home.mkdir(parents=True)
        (home / "bgp.ivy").write_text("#lang ivy1.7\n")
        index_dir = home / ".ivy-index"
        index_dir.mkdir()
        (index_dir / "manifest.json").write_text(
            json.dumps({"version": 20, "protocol": "bgp", "files": {}})
        )
        pickles = ("semantic_model.pickle.gz", "requirement_graph.pickle.gz")
        for name in pickles:
            (index_dir / name).write_bytes(gzip.compress(b"not a pickle"))

        ctx = WorkspaceContext.load(str(tmp_path))

        assert "bgp" not in ctx.protocol_indexes
        assert ctx.index_refusals["bgp"].startswith("its format version is 20;")
        assert sorted(p.name for p in index_dir.iterdir()) == sorted(
            ["manifest.json", *pickles]
        )
