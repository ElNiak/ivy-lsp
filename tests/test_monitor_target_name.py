"""A monitor's requirement names its target by the target's declared name.

Ivy's parser turns every ``before``, ``after``, ``around`` and ``implement`` block
into a mixer action named after its target with each ``.`` turned into ``_``
(``foo_step[before1]``), and a ``MixinDecl`` whose ``mixee()`` is the target's
fully qualified declared name, resolved from the block's scope outward. A
requirement in such a block names its target by ``mixee()``: ``foo.step``, never
``foo_step``; ``other.x`` written inside ``object a``, never ``a.other_x``. A target
that a module's parameter names (``before act`` in ``module m(act)``) is named by the
module, ``m.act``: which action it is differs from one ``instance`` to the next.

The shapes below are a top-level dotted target, a target written inside an
object or a module, an ``implement`` and an ``around`` block (which the parser
splits into a ``before`` and an ``after``), an outward reference, a name both an
object and the top level declare, and a monitor after a body-less action.

The lexer and the pattern tokens give every shape the same names and kinds: they look
a target up in the objects around its block, innermost first, among the actions the
file declares, split an ``around`` at its ``...``, and give a body-less action no block
that follows it. A target declared in another file keeps its written name there.
"""

import ivy  # noqa: F401
import pytest

from ivy_lsp.lsp import index_builder
from tests.helpers.requirement_tiers import TIERS, requirement_rows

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
        "object foo = {\n    action step(x:t)\n"
        "    before step {\n        require x ~= x;\n    }\n"
        "    after step {\n        ensure true;\n    }\n}\n",
        [("ensure", "after", "foo.step"), ("require", "before", "foo.step")],
    ),
    "a target inside a module, through its instance": (
        "module mm = {\n    action go(x:t)\n"
        "    after go {\n        ensure true;\n    }\n"
        "    before go {\n        require x ~= x;\n    }\n}\n\ninstance bar : mm\n",
        [("ensure", "after", "mm.go"), ("require", "before", "mm.go")],
    ),
    "a two-level target, from the middle level and from the top": (
        "object a = {\n    object b = {\n        action h(x:t)\n    }\n"
        "    before b.h {\n        require x ~= x;\n    }\n}\n\n"
        "after a.b.h {\n    ensure true;\n}\n",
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
    "a module's parameter, and an action of one": (
        "action step(x:t)\n\nobject o = {\n    action go(x:t)\n}\n\n"
        "module m(act, ifc) = {\n    before act(x:t) {\n        require x = x;\n"
        "    }\n    module inner(n:t) = {\n        before ifc.go(x:t) {\n"
        "            require x = x;\n        }\n    }\n}\n\n"
        "instance i : m(step, o)\n",
        [("require", "before", "m.act"), ("require", "before", "m.ifc.go")],
    ),
    "a parameter named as an action outside the module": (
        "action act(x:t)\n\nobject ob = {\n    module m(act) = {\n"
        "        before act(x:t) {\n            require x = x;\n        }\n    }\n"
        "}\n\nafter act(x:t) {\n    ensure true;\n}\n",
        [("ensure", "after", "act"), ("require", "before", "ob.m.act")],
    ),
}


@pytest.mark.parametrize("tier", TIERS)
@pytest.mark.parametrize("shape", list(SHAPES))
def test_every_tier_names_the_target_by_its_declared_name(shape, tier):
    body, want = SHAPES[shape]
    reqs = requirement_rows(HEAD + body, tier)
    assert sorted((r.kind, r.mixin_kind, r.monitor_action) for r in reqs) == want


@pytest.mark.parametrize("tier", ["lexer", "regex"])
@pytest.mark.parametrize(
    ("header", "want"),
    [
        ("before foo.step(x:t) returns (r:t)", [("before", "foo.step")]),
        ("after far.step", [("after", "far.step")]),
        ("implement type t with t\nbefore foo.step", [("before", "foo.step")]),
        ("method go(x:t) =", [("direct", "go")]),
        ("action go(x:t)\naction no = *\nafter go", [("after", "go")]),
    ],
)
def test_a_light_tier_reads_a_header_as_ivy_does(header, want, tier):
    """A restated return, a far target, a method, and headers that open no body."""
    reqs = requirement_rows(HEAD + STEP + f"{header} {{\n    require true;\n}}\n", tier)
    assert [(r.mixin_kind, r.monitor_action) for r in reqs] == want


@pytest.mark.parametrize("tier", ["lexer", "regex"])
def test_an_unterminated_body_gives_no_row_and_hides_none(tier):
    """The block being typed is not read; the one before it is."""
    whole = "before foo.step {\n    require true;\n}\n"
    typed = "after foo.step {\n    ensure"
    reqs = requirement_rows(HEAD + STEP + whole + typed, tier)
    assert [(r.mixin_kind, r.monitor_action) for r in reqs] == [("before", "foo.step")]


@pytest.mark.parametrize("tier", TIERS)
def test_a_statement_in_a_comment_or_native_code_gives_no_row(tier):
    """Neither its braces nor its keywords are Ivy's."""
    body = (
        "# before foo.step { require false; }\n<<< header\nvoid require() { {\n>>>\n"
        "before foo.step {\n    # } require false;\n    require true;\n}\n"
    )
    reqs = requirement_rows(HEAD + STEP + body, tier)
    assert [(r.monitor_action, r.formula_text) for r in reqs] == [("foo.step", "true")]


@pytest.mark.parametrize("tier", TIERS)
def test_a_lone_quote_in_native_code_hides_no_later_line(tier):
    """A C++ string ends on its line, so two quotes do not hide the block between."""
    native = '<<< header\n// 6" wide\n>>>\n'
    body = native + "before foo.step {\n    require true;\n}\n" + native
    reqs = requirement_rows(HEAD + STEP + body, tier)
    assert [r.monitor_action for r in reqs] == ["foo.step"]


@pytest.mark.parametrize("tier", ["lexer", "regex"])
@pytest.mark.parametrize("word", ["template", "process"])
def test_a_word_ivy_does_not_reserve_opens_no_scope(word, tier):
    """At the language version read here both are plain names."""
    body = word + " mm = {\n    action go\n    before go { require true; }\n}\n"
    reqs = requirement_rows(HEAD + body, tier)
    assert [r.monitor_action for r in reqs] == ["go"]


@pytest.mark.parametrize("tier", ["lexer", "regex"])
def test_a_nested_mark_does_not_split_an_around(tier):
    """Only a ``...`` of the body's own level does; with none it stays an ``around``."""
    body = "around foo.step {\n    { ... };\n    require true;\n}\n"
    reqs = requirement_rows(HEAD + STEP + body, tier)
    assert [r.mixin_kind for r in reqs] == ["around"]


def test_the_stored_index_format_records_the_declared_target():
    """From format 10 on, a stored requirement names its declared target."""
    assert index_builder.INDEX_FORMAT_VERSION >= 10
