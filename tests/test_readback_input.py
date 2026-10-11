"""The auditor must never see the RFC tag that names the answer."""

import sys
from pathlib import Path

IVY_ROOT = Path(__file__).resolve().parent.parent
if str(IVY_ROOT) not in sys.path:
    sys.path.insert(0, str(IVY_ROOT))

from ivy_lsp.core.semantic.readback_input import build_blind_input

SOURCE = """#lang ivy1.7

action open_msg(h: hold_time) = {
    # [rfc4271:4.2.2] Hold Time MUST be zero or at least three seconds
    require h = 0 | h >= 3;
}
"""

# The majority shape in the real corpus (68 occurrences vs. 30 for the
# leading-comment shape above): the tag sits on the same line as the code
# it annotates.
SAME_LINE_SOURCE = (
    "#lang ivy1.7\n"
    "\n"
    "action open_msg(h: hold_time) = {\n"
    "    require h = 0 | h >= 3;"
    " # [rfc4271:4.2.2] Hold Time MUST be zero or at least three seconds\n"
    "}\n"
)

# A standalone RFC-tagged comment followed by a blank line and no code at
# all -- a section header, not an annotation. `_annotated_code`'s look-ahead
# must give up at the blank line rather than walking past it into unrelated
# code further down the file.
SECTION_HEADER_SOURCE = """#lang ivy1.7

# [rfc4271:4.2] Hold Time negotiation

action open_msg(h: hold_time) = {
    require h = 0 | h >= 3;
}
"""

# Long enough that a small context_lines and a large one produce visibly
# different windows, so the start/end truncation arithmetic is exercised
# rather than always collapsing to the whole file.
_PADDING = [f"action noop{n}() = {{ }}" for n in range(10)]
_TAIL = [f"action tail{n}() = {{ }}" for n in range(10)]
LONG_SOURCE = "\n".join(
    ["#lang ivy1.7", ""]
    + _PADDING
    + [
        "action open_msg(h: hold_time) = {",
        "    # [rfc4271:4.2.2] Hold Time MUST be zero or at least three seconds",
        "    require h = 0 | h >= 3;",
        "}",
    ]
    + _TAIL
)


def test_the_rfc_tag_is_absent_from_the_blind_input():
    blind = build_blind_input(SOURCE, line=4)
    assert "rfc4271" not in blind
    assert "MUST" not in blind


def test_the_predicate_survives():
    blind = build_blind_input(SOURCE, line=4)
    assert "require h = 0 | h >= 3" in blind


def test_surrounding_action_context_survives():
    blind = build_blind_input(SOURCE, line=4)
    assert "action open_msg" in blind


def test_out_of_range_line_is_empty():
    assert build_blind_input(SOURCE, line=999) == ""


def test_same_line_tag_shape_blinds_correctly():
    """The majority corpus shape (68/98 tagged lines) has no fixture above.

    A regression that broke blindness for `require ...; # [tag]` would pass
    every other test in this file, because they all use the leading-comment
    shape instead.
    """
    blind = build_blind_input(SAME_LINE_SOURCE, line=3)
    assert "rfc4271" not in blind
    assert "MUST" not in blind
    assert "require h = 0 | h >= 3" in blind


def test_standalone_section_header_comment_returns_empty():
    """Exercises `_annotated_code`'s look-ahead-to-blank-line branch.

    Every other test in this file points `line` straight at a non-blank
    code line, so `_annotated_code` returns on its first branch and the
    look-ahead loop never runs. Here the tagged line is itself blank after
    masking, forcing the loop to run and hit the blank raw line that ends
    the search -- the mechanism that stops a section-header comment from
    leaking whatever masked text happens to follow it in the file.
    """
    assert build_blind_input(SECTION_HEADER_SOURCE, line=2) == ""


def test_small_context_excludes_lines_a_large_context_includes():
    """Pins the start/end windowing arithmetic to something observable.

    With the short fixtures used elsewhere in this file, any `context_lines`
    from 2 to 12 collapses to the same full-file window, so the truncation
    logic could be deleted entirely and nothing here would notice. This
    fixture is long enough that a small window and a large one differ.
    """
    small = build_blind_input(LONG_SOURCE, line=14, context_lines=2)
    large = build_blind_input(LONG_SOURCE, line=14, context_lines=12)
    assert "noop9" not in small
    assert "noop9" in large
