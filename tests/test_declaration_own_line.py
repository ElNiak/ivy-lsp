"""A declaration's line is the line it is written on, whatever precedes it.

Every scanner below finds declarations with a multiline regex and turns the
match into a line. A declaration that follows a blank line, an indented blank
line or several blank lines must still be reported on its own line, and so must
the first statement of a block, which follows the line of its ``{``. All lines
here are 0-based, as the engine counts them.

The fixture's expected lines are looked up by the declaration's own text, so the
fixture can be edited without re-counting.
"""

import json
import os

import pytest

from ivy_lsp.core.analysis import pattern_library as pl
from ivy_lsp.core.analysis.light_mode_extractor import (
    extract_exports_imports_light,
    extract_requirements_light,
)
from ivy_lsp.core.analysis.requirement_graph import (
    EdgeType,
    PropertyNode,
    RequirementGraph,
    RequirementNode,
    StateVarNode,
    StateWrite,
)
from ivy_lsp.core.parsing.reference_extraction import extract_references_regex
from ivy_lsp.core.parsing.tiered_extractor import TieredExtractor
from ivy_lsp.lsp.ui.code_lens import compute_code_lenses
from tests.helpers.mcp_helpers import extract_text, get_mcp_app

pytestmark = pytest.mark.unit

PATH = os.path.abspath("own_line.ivy")

_LINES = [
    "#lang ivy1.7",
    "",
    "include pkt_types",
    "",
    "object pkt = {",
    "    type this = struct {",
    "        len : u16",
    "    }",
    "    ",
    "    instance ser : serdes(this, bytes, pkt_ser, pkt_deser)",
    "",
    "",
    '    attribute send.weight = "2"',
    "}",
    "",
    "",
    "module timer(t) = {",
    "    action fire",
    "}",
    "    ",
    "instance clk : timer(pkt)",
    "",
    "variant this of pkt = struct {",
    "    data : u16",
    "}",
    "",
    "type this = { idle, busy }",
    "",
    "export send",
    "    ",
    "import recv",
    "",
    "",
    "relation up(X : pkt)",
    "",
    "action handle = {",
    "",
    "    up(X) := true",
    "}",
    "",
    "before send {",
    "    require up(pkt);",
    "}",
    "",
    "after send {",
    "",
    "    ensure true;",
    "}",
    "",
    "implement net.recv(s : sock) {",
    "    call handle;",
    "}",
    "",
    "invariant [inv1] up(X) -> up(X)",
]
SOURCE = "\n".join(_LINES) + "\n"


def _line(prefix: str) -> int:
    """The 0-based line whose text, after its indentation, starts with *prefix*."""
    (index,) = [i for i, text in enumerate(_LINES) if text.lstrip().startswith(prefix)]
    return index


def _blank(line: int) -> bool:
    return not _LINES[line].strip()


class _LexerFailed:
    """A token stream reporting a lexing error, so the regex extractors run."""

    error_info = "lexing failed"


def _requirements_by_regex(source: str):
    return extract_requirements_light(source, PATH, token_stream=_LexerFailed())


def test_the_fixture_has_each_kind_of_blank_line_before_a_declaration():
    """Pinned so an edit to the fixture cannot quietly drop a case."""
    assert _LINES[_line("object pkt") - 1] == ""
    assert _LINES[_line("instance ser") - 1] == "    "
    assert _blank(_line("attribute send") - 1) and _blank(_line("attribute send") - 2)
    assert _LINES[_line("require up") - 1] == "before send {"


def test_every_pattern_opens_on_its_declaration():
    found = {
        (p.kind.value, p.name): p.line for p in pl.detect_all_patterns(SOURCE, PATH)
    }

    assert found[("variants", "pkt")] == _line("object pkt")
    assert found[("entity", "pkt")] == _line("object pkt")
    assert found[("serdes", "ser")] == _line("instance ser")
    assert found[("monitors", "weight.send")] == _line("attribute send")
    assert found[("module", "timer")] == _line("module timer")
    assert found[("module", "clk")] == _line("instance clk")
    assert found[("variants", "variant_of_pkt")] == _line("variant this of pkt")
    assert found[("variants", "type_enum")] == _line("type this = {")
    assert found[("monitors", "export.send")] == _line("export send")
    assert found[("monitors", "before.send")] == _line("before send")
    assert found[("monitors", "after.send")] == _line("after send")
    for (kind, name), line in found.items():
        if line is not None:
            assert not _blank(line), (kind, name, line)


def test_an_include_opens_on_its_own_line():
    (chain,) = pl.detect_include_chain(SOURCE, PATH)
    assert chain.details["includes"] == [
        {"name": "pkt_types", "line": _line("include pkt_types")}
    ]


def test_tier3_symbols_start_on_their_declaration():
    result = TieredExtractor(skip_tier1=True).extract(SOURCE, PATH, force_tier=3)
    assert result.tier_used == 3

    def walk(symbols):
        for symbol in symbols:
            yield symbol
            yield from walk(symbol.children)

    symbols = list(walk(result.symbols))
    first_line = {}
    for symbol in symbols:
        first_line.setdefault(symbol.name, symbol.range[0])
        assert not _blank(symbol.range[0]), (symbol.name, symbol.range)
    assert first_line["pkt"] == _line("object pkt")
    assert first_line["timer"] == _line("module timer")
    assert first_line["up"] == _line("relation up")
    assert first_line["handle"] == _line("action handle")


def test_a_call_reference_takes_its_own_line():
    result = TieredExtractor(skip_tier1=True).extract(SOURCE, PATH, force_tier=2)
    assert result.tier_used == 2

    refs = extract_references_regex(SOURCE, PATH, result.symbols)
    # Every name a body holds is a candidate (never the variable `X`): `handle`'s
    # `up(X) := true` and `before send`'s `require up(pkt)` give theirs on their own
    # lines too.
    assert sorted(
        ((r.source_name, r.source_line, r.target_name, r.line) for r in refs),
        key=repr,
    ) == sorted(
        [
            ("handle", _line("action handle"), "up", _line("up(X) := true")),
            ("send", None, "pkt", _line("require up")),
            ("send", None, "up", _line("require up")),
            ("net.recv", None, "handle", _line("call handle")),
        ],
        key=repr,
    )


def test_regex_requirements_take_their_own_lines_and_ids():
    requirements, writes = _requirements_by_regex(SOURCE)

    by_kind = {req.kind: req for req in requirements}
    assert by_kind["require"].line == _line("require up")
    assert by_kind["require"].id == f"{PATH}:{_line('require up')}:0"
    assert by_kind["ensure"].line == _line("ensure true")
    assert by_kind["ensure"].id == f"{PATH}:{_line('ensure true')}:0"
    assert writes == [StateWrite("up", PATH, _line("up(X) := true"), "handle")]


def test_the_first_statement_of_a_block_is_not_on_the_brace_line():
    """A block's body starts right after ``{``, where ``^`` also matches."""
    requirements, _ = _requirements_by_regex("before step {\n    require ready;\n}\n")
    assert [req.line for req in requirements] == [1]


def test_regex_exports_and_imports_take_their_own_lines():
    info = extract_exports_imports_light(SOURCE, PATH, token_stream=_LexerFailed())
    assert info.export_lines == {"send": _line("export send")}
    assert info.import_lines == {"recv": _line("import recv")}


def test_code_lenses_open_on_their_declaration():
    graph = RequirementGraph()
    graph.add_state_var(
        StateVarNode(
            id="/up",
            name="up",
            qualified_name="up",
            file=PATH,
            line=0,
            is_relation=True,
            protocol="",
        )
    )
    requirement = RequirementNode(
        id=f"{PATH}:{_line('require up')}",
        kind="require",
        formula_text="up(pkt)",
        line=_line("require up"),
        start_col=0,
        file=PATH,
        monitor_action="send",
        mixin_kind="before",
    )
    graph.add_requirement(requirement)
    graph.add_edge(requirement.id, EdgeType.CONSTRAINS, "/send")
    graph.add_edge(requirement.id, EdgeType.READS, "/up")
    invariant = PropertyNode(
        id=f"{PATH}:{_line('invariant')}",
        kind="invariant",
        name="inv1",
        formula_text="up(X) -> up(X)",
        file=PATH,
        line=_line("invariant"),
    )
    graph.add_property(invariant)
    graph.add_edge(invariant.id, EdgeType.READS, "/up")

    class _Indexer:
        requirement_graph = graph
        include_graph = None
        resolver = None

    lens_lines = {
        lens.range.start.line for lens in compute_code_lenses(_Indexer(), PATH, SOURCE)
    }
    assert {
        _line("before send"),
        _line("relation up"),
        _line("invariant"),
    } <= lens_lines
    assert not any(_blank(line) for line in lens_lines), sorted(lens_lines)


@pytest.mark.parametrize(
    "action, handler",
    [
        ("net.recv", "recv_handler"),
        ("net.connected", "connected_handler"),
        ("net.accept", "accept_handler"),
    ],
)
def test_a_shim_handler_is_an_implement_block(action, handler):
    """A shim's network handlers are ``implement`` blocks, not monitors."""
    source = f"#lang ivy1.7\n\nimplement {action}(s : sock) {{\n    call handle;\n}}\n"
    shims = [(p.name, p.details["type"], p.line) for p in pl.detect_shims(source, PATH)]
    assert (action, handler, 2) in shims


def test_validation_sees_the_recv_handler_an_entity_has():
    result = pl.PatternValidationResult(
        protocol="p", detected=pl.detect_all_patterns(SOURCE, PATH)
    )
    assert pl.PatternCrossReferencer(result).validate_shim_completeness() == []


@pytest.mark.asyncio
async def test_ivy_diagnostics_shows_an_unmonitored_export_on_its_own_line(tmp_path):
    """The MCP tool counts from 1: the export is on line 6, after two blank lines."""
    stack = tmp_path / "protocol-testing" / "linep" / "linep_stack"
    stack.mkdir(parents=True)
    (stack / "linep_frame.ivy").write_text(
        "#lang ivy1.7\n\naction send = { }\n\n\nexport send\n"
    )
    mcp = get_mcp_app(workspace_root=str(tmp_path))
    result = await mcp.call_tool(
        "ivy_diagnostics",
        {"relative_path": "linep/linep_stack/linep_frame.ivy", "layers": ["pattern"]},
    )
    data = json.loads(extract_text(result))

    (diagnostic,) = [
        d for d in data["diagnostics"] if d["code"] == "ivy.action.noMonitor"
    ]
    assert diagnostic["line"] == 6
    assert diagnostic["message"] == (
        "Exported action 'send' has no before, after or around monitor in this file."
    )
    assert (
        diagnostic["explanation"]
        == "Either this file has no before, after or around monitor for this action, "
        "or no requirement in scope constrains it. Add a monitor with a requirement "
        "to verify its behavior."
    )
