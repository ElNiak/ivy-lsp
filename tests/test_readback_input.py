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
