"""Navigation at a method call through a local copied from a formal or a local.

``var q := p; call q.poke``: Ivy gives the copy its source's sort, a written one (a
formal's, a ``var p : S`` local's) or the one the source's own initialiser gives, so
go-to-definition and hover at ``poke`` answer that sort's member, as the ``CALLS``
edges of ``tests/test_calls_only_edges.py``'s copied-local section reach it. The tests
read ``NAV_COPIES``: ``COPIED_LOCALS``, the text of that section, with a
decoy of the member's name declared first, the row a lookup by the word ranks first.
"""

from __future__ import annotations

import ivy.ivy_ast  # noqa: F401
import pytest

from ivy_lsp.infra.utils.scope_ranking import FileScope
from ivy_lsp.infra.utils.symbol_resolver import ensure_deep_parsed
from ivy_lsp.lsp.navigation.hover import format_hover_content
from ivy_lsp.lsp.navigation.method_call_rows import method_call_rows
from tests.helpers.navigation_requests import (
    as_locations,
    cursor_at,
    definition_at,
    hover_text,
    index_files,
)
from tests.helpers.navigation_texts import COPIED_LOCALS

pytestmark = pytest.mark.unit

# A decoy of the member's name. A lookup by the word ranks a file's rows by their
# line, so the decoy comes before every other declaration of the name.
COPY_DECOYS = """
object decoy = {
    action poke(y:idx)
}
"""

NAV_COPIES = COPIED_LOCALS.replace(
    "\nobject leaf =", COPY_DECOYS + "\nobject leaf =", 1
)

# Each call through a copied local whose sort is known, by the form of the copy.
COPY_CALLS = [
    pytest.param("call qf.poke", id="a_formals_copy"),
    pytest.param("call qt.poke", id="a_typed_locals_copy"),
    pytest.param("call bc.poke", id="a_copy_of_a_local_typed_by_a_call"),
    pytest.param("call bf.poke", id="a_copy_of_a_local_typed_by_a_field_read"),
    pytest.param("call bv.poke", id="a_copy_of_a_local_typed_by_a_state_read"),
    pytest.param("call bb.poke", id="a_copy_of_a_copy"),
    pytest.param("call own.poke", id="a_copy_of_the_formal_it_hides"),
    pytest.param("call qh.poke", id="a_copy_of_a_local_hiding_a_formal"),
    pytest.param("call br.poke", id="a_field_read_through_a_formals_copy"),
    pytest.param("call qr.poke", id="a_return_formals_copy"),
    pytest.param("call ib.poke", id="an_outer_locals_copy_in_a_nested_block"),
    pytest.param("call qe.poke", id="a_formal_applied_to_nothing"),
]


@pytest.fixture
def copies(tmp_path):
    """Index ``NAV_COPIES`` as ``copies.ivy``; give the indexer and the path."""
    return index_files(tmp_path, {"copies.ivy": NAV_COPIES}), tmp_path / "copies.ivy"


def _leaf_poke(indexer, path):
    """Return the one row of ``leaf.poke``, the file parsed in full first."""
    ensure_deep_parsed(indexer, str(path))
    rows = indexer.lookup_symbol("leaf.poke") or []
    assert len(rows) == 1, rows
    return rows[0]


class TestTheFixture:
    def test_the_decoy_comes_before_the_member(self):
        assert NAV_COPIES.index("object decoy") < NAV_COPIES.index("object leaf")


class TestACopiedLocal:
    """At a call through a copied local, its source's sort's member.

    The copy takes its source's sort, so the method-call resolver answers
    ``leaf.poke``, never the lookup by the word, whose decoy ranks first.
    """

    @pytest.mark.parametrize("statement", COPY_CALLS)
    def test_definition_lands_on_the_sources_sorts_member(self, copies, statement):
        indexer, path = copies
        answer = definition_at(indexer, path, cursor_at(NAV_COPIES, statement, "poke"))
        assert answer == as_locations([_leaf_poke(indexer, path)])

    @pytest.mark.parametrize("statement", COPY_CALLS)
    def test_hover_shows_the_sources_sorts_member(self, copies, statement):
        indexer, path = copies
        at = cursor_at(NAV_COPIES, statement, "poke")
        value = hover_text(indexer, path, at.line, at.character)
        assert value == format_hover_content(_leaf_poke(indexer, path).symbol)

    def test_a_some_binders_copy_gets_no_member_row(self, copies):
        """A copy of a ``some`` binder gives no member row: its sort is never read."""
        indexer, path = copies
        ensure_deep_parsed(indexer, str(path))
        lines = NAV_COPIES.split("\n")
        scope = FileScope.of(indexer, str(path))
        at = cursor_at(NAV_COPIES, "call qx.poke", "poke")
        assert method_call_rows(indexer, str(path), at, lines, scope).rows == []
        # Positive control: a formal's copy of the same sort.
        control = cursor_at(NAV_COPIES, "call qf.poke", "poke")
        rows = method_call_rows(indexer, str(path), control, lines, scope).rows
        assert as_locations(rows) == as_locations([_leaf_poke(indexer, path)])

    def test_a_member_read_through_an_inferred_copy_gets_no_member_row(self, copies):
        """Through a member read on a copy of an inferred local, no member row.

        ``var ai := make_rec; var bi := ai; var ci := bi.g; call ci.poke``: ``bi``
        carries ``ai``'s inferred receiver, and a member read through an inferred
        local types nothing, so the scan reads no method call at ``ci.poke``.
        """
        indexer, path = copies
        ensure_deep_parsed(indexer, str(path))
        lines = NAV_COPIES.split("\n")
        scope = FileScope.of(indexer, str(path))
        at = cursor_at(NAV_COPIES, "call ci.poke", "poke")
        assert method_call_rows(indexer, str(path), at, lines, scope).rows == []
        # Positive control: the same member read through a formal's copy.
        control = cursor_at(NAV_COPIES, "call br.poke", "poke")
        rows = method_call_rows(indexer, str(path), control, lines, scope).rows
        assert as_locations(rows) == as_locations([_leaf_poke(indexer, path)])
