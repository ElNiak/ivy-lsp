"""Characterisation: pin `pattern_library`'s detectors before the regex migration.

`core/patterns.py` is being adopted as the canonical home for every
declaration-level Ivy regex, and `pattern_library` is one of the sites that will
stop compiling its own. This file exists so that migration is provably
behaviour-preserving: it records what the detectors do *today*, on one fixture
that exercises every declaration form they look for.

**This is a characterisation test, not a specification.** It pins current
behaviour including behaviour that is wrong -- see the two `WAVE 2` blocks at the
bottom. Do not "fix" an assertion here because the value looks off; either the
migration changed behaviour it was supposed to preserve (a bug in the migration)
or it changed behaviour it was supposed to change (update the assertion and say
so in the commit).

`pattern_library` is a design-idiom detector, not a duplicate grammar: it answers
"does this model follow the serdes/variant/monitor idioms", which no other
surface answers. It keeps its idiom-shaped patterns (`SERDES_INSTANCE_RE`,
`TYPE_STRUCT_RE`, `WEIGHT_ATTR_RE`, ...) and redirects only the declaration-level
ones.
"""

import pytest

from ivy_lsp.core.analysis import pattern_library as pl
from ivy_lsp.core.patterns import IMPORT_RE

pytestmark = pytest.mark.unit


# One fixture exercising every declaration form the detectors look for. Keep it
# byte-stable: the assertions below carry observed line numbers, so an edit here
# shifts them all.
#
# Each line is the 0-based line its declaration is written on. Until the
# declaration patterns spelled their indentation `^[^\S\n]*`, a declaration
# after a blank line was reported on that blank line, one short; the pins marked
# "after the blank line" below moved from that line to the declaration's.
SOURCE = """#lang ivy1.7

include bgp_types
include bgp_frame

object bgp_msg = {
    type this = struct {
        marker : marker_id,
        length : msg_length
    }

    instance idx : unbounded_sequence
    instance ser : serdes(this, bytes, msg_ser, msg_deser)

    action handle_open(m : this) returns (ok : bool)

    export action handle_open
    export handle_notify
    import action send_raw

    relation established(C : conn_id)
    function peer_of(C : conn_id) : peer_id

    attribute handle_open.weight = "3"
}

module bgp_timer(t) = {
    action fire
}

variant this of bgp_msg = struct {
    suberror : suberr_code
}

type this = { idle, connect, active, established }

before handle_open {
    require true;
}

after handle_open {
    ensure ok;
}

around send_raw {
    ...
}

implement send_raw {
    call _finalize;
}
"""


def _named(instances):
    """`(name, line)` pairs, the identity a detector assigns each hit."""
    return [(i.name, i.line) for i in instances]


def test_detect_serdes_finds_the_instance_and_unpacks_its_args():
    found = pl.detect_serdes(SOURCE, "f.ivy")
    assert _named(found) == [("ser", 12)]
    assert found[0].details["args"] == ["this", "bytes", "msg_ser", "msg_deser"]
    assert found[0].details["message_type"] == "this"
    assert found[0].details["ser_name"] == "msg_ser"
    assert found[0].details["deser_name"] == "msg_deser"


def test_detect_variants_covers_struct_object_variant_and_enum():
    found = pl.detect_variants(SOURCE, "f.ivy")
    assert _named(found) == [
        ("bgp_msg", 5),  # after the blank line 4
        ("variant_of_bgp_msg", 30),  # after the blank line 29
        ("type_enum", 34),  # after the blank line 33
    ]
    assert [i.details["type"] for i in found] == ["struct_object", "variant", "enum"]
    assert found[0].details["fields"] == [
        {"name": "marker", "type": "marker_id"},
        {"name": "length", "type": "msg_length"},
    ]
    assert found[2].details["values"] == ["idle", "connect", "active", "established"]


def test_detect_modules_finds_definition_and_instance():
    found = pl.detect_modules(SOURCE, "f.ivy")
    # Both after a blank line: bgp_timer after 25, idx after 10.
    assert _named(found) == [("bgp_timer", 26), ("idx", 11)]
    assert found[0].details == {"type": "definition", "params": ["t"]}
    assert found[1].details["module"] == "unbounded_sequence"


def test_detect_entities_classifies_the_object():
    found = pl.detect_entities(SOURCE, "f.ivy")
    assert _named(found) == [("bgp_msg", 5)]  # after the blank line 4
    assert found[0].details["role_type"] == "symmetric"
    assert found[0].details["modules"] == ["bgp_timer"]


def test_detect_shims_finds_nothing_without_a_shim_idiom():
    """The fixture has no shim: pinned so the migration cannot invent one."""
    assert pl.detect_shims(SOURCE, "f.ivy") == []


def test_detect_monitors_covers_mixins_finalize_export_and_weight():
    """`detect_monitors` returns four different kinds of thing, not just mixins.

    The `_finalize`, `export` and `weight` entries ride in the same list, which
    is why a change to `EXPORT_RE` shows up here rather than in a detector named
    after exports.

    UPDATED by the canonical-pattern migration, on both counts it predicted:
    ``implement.send_raw`` is gone (an implementation is not a monitor) and
    ``export.handle_notify`` has appeared (bare exports are now seen). Every
    other detector's output is unchanged, which is what made those two
    attributable to the intended change rather than to collateral.
    """
    found = pl.detect_monitors(SOURCE, "f.ivy")
    assert _named(found) == [
        ("before.handle_open", 36),  # after the blank line 35
        ("after.handle_open", 40),  # after the blank line 39
        ("around.send_raw", 44),  # after the blank line 43
        ("_finalize", None),  # only called here, never declared: no line
        ("export.handle_open", 16),  # after the blank line 15
        ("export.handle_notify", 17),
        ("weight.handle_open", 23),  # after the blank line 22
    ]
    assert [i.details.get("mixin_kind") for i in found[:3]] == [
        "before",
        "after",
        "around",
    ]
    assert all(i.details["has_generating_guard"] is False for i in found[:3])


# ---------------------------------------------------------------------------
# The two behaviour changes the migration set out to make. Both have LANDED;
# these now pin the corrected behaviour rather than the defect. Everything above
# survived the migration unchanged, which is what makes these two attributable.
# ---------------------------------------------------------------------------


def test_export_detection_now_sees_bare_exports():
    """`export handle_notify` used to be invisible; canonical EXPORT_RE sees it.

    The old pattern required a literal `action` keyword, so it matched only
    `export action handle_open`. On the real corpus that is not a corner case --
    the overwhelming majority of `export` lines are the bare form -- and that one
    missing token is what made the MCP and LSP sides of the `ivy.action.noMonitor`
    check disagree by an order of magnitude.
    """
    assert pl.EXPORT_RE.findall(SOURCE) == ["handle_open", "handle_notify"]
    assert IMPORT_RE.findall(SOURCE) == ["send_raw"]

    exports = [
        i.name for i in pl.detect_monitors(SOURCE, "f.ivy") if "export." in i.name
    ]
    assert exports == ["export.handle_open", "export.handle_notify"]


def test_implement_is_no_longer_classified_as_a_monitor():
    """A monitor is `before` / `after` / `around`; `implement` is not one.

    An `implement` block supplies an implementation body, which is a different
    thing, and conflating them mislabelled every implementation as a monitor.
    `pattern_library` now sources `MONITOR_BLOCK_RE` from canonical, which
    excludes `implement`, and `IMPLEMENT_BLOCK_RE` carries it separately.

    **Narrowing the glossary must not narrow any scan.** Requirement text does
    live inside `implement` blocks, so a block-finder looking for requirements
    still has to visit them -- it now composes the two patterns instead of
    relying on one over-broad one.
    """
    from ivy_lsp.core.patterns import IMPLEMENT_BLOCK_RE, MONITOR_BLOCK_RE

    assert MONITOR_BLOCK_RE.findall(SOURCE) == [
        ("before", "handle_open"),
        ("after", "handle_open"),
        ("around", "send_raw"),
    ]
    assert IMPLEMENT_BLOCK_RE.findall(SOURCE) == [("implement", "send_raw")]

    # Composed, the two cover exactly what the old over-broad pattern did.
    assert (
        len(MONITOR_BLOCK_RE.findall(SOURCE)) + len(IMPLEMENT_BLOCK_RE.findall(SOURCE))
        == 4
    )


# ---------------------------------------------------------------------------
# The `_finalize` row's line is its declaration's line. It was always None
# (shown as 0, "no location"), though a test declares `_finalize` on a real line.
# ---------------------------------------------------------------------------

# A test file as the corpus writes one: the boilerplate comment names `_finalize`
# first, a monitor calls it, and the declaration comes last, after a blank line.
# Only the declaration is the pattern's line.
_FINALIZE_LINES = [
    "#lang ivy1.7",
    "",
    "# When the test is complete, the tester calls the special action `_finalize`.",
    "",
    "after handle_open {",
    "    call _finalize;",
    "}",
    "",
    "export action _finalize = {",
    "    require true;",
    "}",
]
_FINALIZE_SOURCE = "\n".join(_FINALIZE_LINES) + "\n"


def _finalize_lines(source):
    """The lines of the `_finalize` rows `detect_monitors` returns for *source*."""
    return [
        i.line for i in pl.detect_monitors(source, "f.ivy") if i.name == "_finalize"
    ]


def test_a_declared_finalize_shows_its_declarations_line():
    """The line is the declaration's, not the first mention's.

    The comment and the call both mention `_finalize` before it is declared, so a
    line taken from the first mention would point at either of them.
    """
    declaration = _FINALIZE_LINES.index("export action _finalize = {")
    found = pl.detect_monitors(_FINALIZE_SOURCE, "f.ivy")

    assert _finalize_lines(_FINALIZE_SOURCE) == [declaration]
    export = next(i for i in found if i.name == "export._finalize")
    assert export.line == declaration


def test_a_finalize_only_mentioned_in_a_comment_has_no_line():
    """A comment that names `_finalize` still yields the row, with no line.

    Unchanged behaviour, pinned: only a declaration gives the row a line, and a
    file that only calls `_finalize` (``SOURCE`` above) keeps None the same way.
    """
    source = "\n".join(_FINALIZE_LINES[:4] + ["object pkt = {", "}", ""])

    assert _finalize_lines(source) == [None]
