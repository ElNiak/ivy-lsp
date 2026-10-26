"""A monitor's requirement names its target by the target's declared name.

Ivy's parser turns every ``before``, ``after``, ``around`` and ``implement`` block
into a mixer action named after its target with each ``.`` turned into ``_``
(``foo_step[before1]``), and a ``MixinDecl`` whose ``mixee()`` is the target's
fully qualified declared name, resolved from the block's scope outward. A
requirement in such a block names its target by ``mixee()``: ``foo.step``, never
``foo_step``; ``other.x`` written inside ``object a``, never ``a.other_x``.

The shapes below are a top-level dotted target, a target written inside an
object or a module, an ``implement`` and an ``around`` block (which the parser
splits into a ``before`` and an ``after``), an outward reference, a name both an
object and the top level declare, and a monitor after a body-less action. On a
top-level dotted target, the parser, lexer and regex tiers give one name.
"""

from types import SimpleNamespace

import pytest

from ivy_lsp.core.analysis.lexer_requirement_extractor import extract_requirements_lexer
from ivy_lsp.core.analysis.light_mode_extractor import extract_requirements_light
from ivy_lsp.core.analysis.requirement_extractor import extract_requirements_full
from ivy_lsp.core.parsing.parser_session import IvyParserWrapper
from ivy_lsp.lsp import index_builder

try:
    import ivy  # noqa: F401

    HAS_IVY = True
except ImportError:
    HAS_IVY = False

requires_ivy = pytest.mark.skipif(not HAS_IVY, reason="ivy not installed (requires Z3)")

HEAD = "#lang ivy1.7\n\ntype t\n\n"
STEP = "object foo = {\n    action step(x:t)\n}\n\n"
LATER_MONITOR = "object a = {\n    before o.q {\n        require y ~= y;\n    }\n}\n"

# Each shape, with the (kind, mixin_kind, monitor_action) of every requirement in it.
SHAPES = {
    "a top-level dotted target": (
        STEP + "before foo.step {\n    require x ~= x;\n}\n\n"
        "after foo.step {\n    ensure true;\n}\n",
        [("ensure", "after", "foo.step"), ("require", "before", "foo.step")],
    ),
    "a bare target inside its object": (
        "object foo = {\n    action step(x:t)\n    before step {\n        require x ~= x;\n"
        "    }\n    after step {\n        ensure true;\n    }\n}\n",
        [("ensure", "after", "foo.step"), ("require", "before", "foo.step")],
    ),
    "a target inside a module, through its instance": (
        "module mm = {\n    action go(x:t)\n    after go {\n        ensure true;\n    }\n"
        "    before go {\n        require x ~= x;\n    }\n}\n\ninstance bar : mm\n",
        [("ensure", "after", "bar.go"), ("require", "before", "bar.go")],
    ),
    "a two-level target, from the middle level and from the top": (
        "object a = {\n    object b = {\n        action h(x:t)\n    }\n    before b.h {\n"
        "        require x ~= x;\n    }\n}\n\nafter a.b.h {\n    ensure true;\n}\n",
        [("ensure", "after", "a.b.h"), ("require", "before", "a.b.h")],
    ),
    "implement and around on a dotted target": (
        STEP + "implement foo.step {\n    require x ~= x;\n}\n\n"
        "around foo.step {\n    require x ~= x;\n    ...\n    ensure true;\n}\n",
        [
            ("ensure", "after", "foo.step"),
            ("require", "before", "foo.step"),
            ("require", "implement", "foo.step"),
        ],
    ),
    "a top-level bare target": (
        "action go(x:t)\n\nbefore go {\n    require x ~= x;\n}\n",
        [("require", "before", "go")],
    ),
    "an outward reference from inside an object": (
        "object other = {\n    action x(y:t)\n}\n\nobject a = {\n    action h(y:t)\n"
        "    before other.x {\n        require y ~= y;\n    }\n}\n",
        [("require", "before", "other.x")],
    ),
    "a name the object and the top level both declare": (
        "action x(y:t)\n\nobject a = {\n    action x(y:t)\n    before x {\n"
        "        require y ~= y;\n    }\n}\n",
        [("require", "before", "a.x")],
    ),
    "around beside a plain before": (
        "action go(y:t)\n\nbefore go {\n    require y ~= y;\n}\n\n"
        "around go {\n    require y ~= y;\n    ...\n    ensure true;\n}\n",
        [
            ("ensure", "after", "go"),
            ("require", "before", "go"),
            ("require", "before", "go"),
        ],
    ),
    "a body-less action, then a later object's monitor of it": (
        "object o = {\n    action q(y:t)\n}\n\n" + LATER_MONITOR,
        [("require", "before", "o.q")],
    ),
    "a bodied action, then a later object's monitor of it": (
        "object o = {\n    action q(y:t) = {\n    }\n}\n\n" + LATER_MONITOR,
        [("require", "before", "o.q")],
    ),
    "a body-less top-level action, then an object's own monitor": (
        "action z(y:t)\n\nobject a = {\n    action w(y:t)\n    after w {\n"
        "        ensure true;\n    }\n}\n",
        [("ensure", "after", "a.w")],
    ),
}

# Top-level dotted targets, where every tier reads the name as written.
TOP_LEVEL_DOTTED = {
    "one level": SHAPES["a top-level dotted target"][0],
    "two levels": "object a = {\n    object b = {\n        action h(x:t)\n    }\n}\n\n"
    "before a.b.h {\n    require x ~= x;\n}\n\nafter a.b.h {\n    ensure true;\n}\n",
}


def _parser_tier(body, name):
    source = HEAD + body
    result = IvyParserWrapper().parse(source, name)
    assert result.success, f"Parse failed: {result.errors}"
    reqs, _writes = extract_requirements_full(result.ast, name, source)
    return reqs


@requires_ivy
@pytest.mark.parametrize("shape", list(SHAPES))
def test_the_parser_tier_names_the_target_by_its_declared_name(shape):
    body, want = SHAPES[shape]
    reqs = _parser_tier(body, "monitor_target.ivy")
    assert sorted((r.kind, r.mixin_kind, r.monitor_action) for r in reqs) == want


@requires_ivy
@pytest.mark.parametrize("shape", list(TOP_LEVEL_DOTTED))
def test_every_tier_names_a_top_level_dotted_target_alike(shape):
    body = TOP_LEVEL_DOTTED[shape]
    source = HEAD + body
    parser = _parser_tier(body, "parity.ivy")
    lexer, _ = extract_requirements_lexer(source, "parity.ivy")
    # A token stream that carries a lexer error sends the light extractor to its
    # regex tier.
    regex, _ = extract_requirements_light(
        source, "parity.ivy", token_stream=SimpleNamespace(error_info="forced")
    )
    assert {r.extraction_tier for r in regex} == {"regex"}
    readings = [
        sorted((r.monitor_action, r.mixin_kind) for r in reqs)
        for reqs in (parser, lexer, regex)
    ]
    assert readings[0] == readings[1] == readings[2]
    assert readings[0]


def test_the_stored_index_format_records_the_declared_target():
    """Format 10 is the first at which a stored requirement names its declared target."""
    assert index_builder.INDEX_FORMAT_VERSION >= 10
