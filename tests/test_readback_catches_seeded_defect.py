"""Plumbing checks: a seeded mutation reaches the auditor's input.

These tests check that a mutation survives masking and windowing and lands
in the blind input, and that it invalidates the stored read-back key. They
do NOT check that the auditor renders the mutation, or that a human notices
-- neither is unit-testable, and asserting on `build_blind_input` differing
between two sources is close to asserting on `str.replace`. The property
that actually matters is exercised by hand in Step 3.

The corpus holds no known-unfaithful witness (zero trivial assertions, all
nine BGP `require true` removed), so injection is the only way to exercise
the pipeline at all.
"""

import sys
from pathlib import Path

import pytest

IVY_ROOT = Path(__file__).resolve().parent.parent
if str(IVY_ROOT) not in sys.path:
    sys.path.insert(0, str(IVY_ROOT))

from ivy_lsp.core.semantic.readback import witness_hash
from ivy_lsp.core.semantic.readback_input import build_blind_input

FAITHFUL = """#lang ivy1.7
action open_msg(h: hold_time) = {
    # [rfc4271:4.2.2] Hold Time MUST be zero or at least three seconds
    require h = 0 | h >= 3;
}
"""

# Boundary flipped: now admits h = 2, which the requirement forbids.
MUTATED = FAITHFUL.replace("h >= 3", "h > 1")

# Conjunct dropped: now admits every hold time.
WEAKENED = FAITHFUL.replace("require h = 0 | h >= 3;", "require true;")


@pytest.mark.unit
def test_a_boundary_mutation_is_visible_in_the_blind_input():
    assert build_blind_input(FAITHFUL, 3) != build_blind_input(MUTATED, 3)
    assert "h > 1" in build_blind_input(MUTATED, 3)


@pytest.mark.unit
def test_a_boundary_mutation_invalidates_the_stored_readback():
    assert witness_hash("h = 0 | h >= 3", "require") != witness_hash(
        "h = 0 | h > 1", "require"
    )


@pytest.mark.unit
def test_a_dropped_conjunct_is_visible_in_the_blind_input():
    assert "require true" in build_blind_input(WEAKENED, 3)
