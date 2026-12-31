"""The reader of a row's detail in Ivy's parser's shape (engine-landing 412).

``parser_shape_parts`` reads a detail as the stored build's converter reads it, and
navigation reads a member row's arity and sort with it. A detail whose brackets are
left open states no declaration yet (it continues on the next line), so it reads
as no detail at all.
"""

from __future__ import annotations

import pytest

from ivy_lsp.core.parsing.symbol_to_model import parser_shape_parts

pytestmark = [pytest.mark.unit]


class TestADetailThatContinuesReadsAsNone:
    # Each open detail would otherwise read a parameter or a sort: the closed form
    # beside it is the decoy that does, and the open one is the same text cut short.
    @pytest.mark.parametrize(
        "kind,closed,open_",
        [
            pytest.param(
                "function", "(x:t, y:t) : t", "(x:t, y:t) : (t", id="function"
            ),
            pytest.param("individual", ": t", ": (t", id="individual"),
        ],
    )
    def test_an_open_bracket_reads_as_no_detail(self, kind, closed, open_):
        assert parser_shape_parts(kind, closed, "tier1") != parser_shape_parts(
            kind, None, "tier1"
        )
        assert parser_shape_parts(kind, open_, "tier1") == parser_shape_parts(
            kind, None, "tier1"
        )
