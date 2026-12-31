"""Tests for ivy_lsp.core.analysis.formula_analyzer module.

Covers text-based extraction (extract_state_var_references_text).
"""

from __future__ import annotations

import pytest

from ivy_lsp.core.analysis.formula_analyzer import (
    extract_state_var_references_text,
    match_state_var,
)

# ===================================================================
# extract_state_var_references_text  (text-based / light-mode)
# ===================================================================


class TestExtractStateVarReferencesText:
    """Text-based tokenization + matching against known_vars."""

    # 1. Simple match
    def test_simple_match(self):
        result = extract_state_var_references_text("sent_pkt(C, N)", {"sent_pkt"})
        assert result == ["sent_pkt"]

    # 2. Dotted match (full path present in known_vars)
    def test_dotted_match_full_path(self):
        result = extract_state_var_references_text(
            "frame.ack.sent_pkt(C, N)", {"frame.ack.sent_pkt"}
        )
        assert result == ["frame.ack.sent_pkt"]

    # 3. Multiple vars referenced in one formula
    def test_multiple_vars(self):
        result = extract_state_var_references_text(
            "sent_pkt(C, N) & ack_received(C)",
            {"sent_pkt", "ack_received"},
        )
        assert set(result) == {"sent_pkt", "ack_received"}
        assert len(result) == 2

    # 4. No match
    def test_no_match(self):
        result = extract_state_var_references_text(
            "foo(X, Y)", {"sent_pkt", "ack_received"}
        )
        assert result == []

    # 5. Empty formula text
    def test_empty_formula_text(self):
        result = extract_state_var_references_text("", {"sent_pkt"})
        assert result == []

    # 6. Empty known_vars
    def test_empty_known_vars(self):
        result = extract_state_var_references_text("sent_pkt(C, N)", set())
        assert result == []

    # 7. The end of a dotted name is another declaration's name: known_vars has
    #    "sent_pkt", and "frame.ack.sent_pkt" does not read it.
    def test_no_suffix_matching(self):
        result = extract_state_var_references_text(
            "frame.ack.sent_pkt(C, N)", {"sent_pkt", "ack.sent_pkt", "ack"}
        )
        assert result == []

    # 8. Deduplication: same var referenced multiple times
    def test_deduplication(self):
        result = extract_state_var_references_text(
            "sent_pkt(C, N) | sent_pkt(D, M)", {"sent_pkt"}
        )
        assert result == ["sent_pkt"]

    # 9. Complex formula with operators
    def test_complex_formula_with_operators(self):
        result = extract_state_var_references_text(
            "X ~= Y & sent_pkt(C,N) -> ack_received(C)",
            {"sent_pkt", "ack_received"},
        )
        assert set(result) == {"sent_pkt", "ack_received"}
        assert len(result) == 2

    # -- additional edge cases --

    def test_none_formula_text(self):
        """None is falsy, should return empty list."""
        # The function checks ``if not formula_text``, so None works.
        result = extract_state_var_references_text(
            None,  # type: ignore[arg-type]
            {"sent_pkt"},
        )
        assert result == []

    def test_a_field_reads_the_longest_prefix_that_is_known(self):
        """``frame.ack.sent_pkt`` is a field of ``frame.ack``, not of ``frame``."""
        result = extract_state_var_references_text(
            "frame.ack.sent_pkt(C, N)", {"frame", "frame.ack"}
        )
        assert result == ["frame.ack"]

    @pytest.mark.parametrize("name", ["fml:x", "loc:x", "prm:x"])
    def test_a_name_ivys_parser_marks_as_local_never_matches(self, name):
        """Neither does the part of it after the ``:``, nor the part before."""
        result = extract_state_var_references_text(
            f"seen({name}) & {name}.src = x.src", {"x", "fml", "loc", "prm", "seen"}
        )
        assert result == ["seen", "x"]

    def test_a_field_of_an_applied_name_is_not_a_name(self):
        result = extract_state_var_references_text("sent(C).src = Y", {"src", "sent"})
        assert result == ["sent"]

    def test_no_partial_identifier_match(self):
        """'pkt' should NOT match inside 'sent_pkt' as a standalone token.

        The regex tokenizer extracts whole identifiers, so partial matches are excluded.
        """
        result = extract_state_var_references_text("sent_pkt(C, N)", {"pkt"})
        # 'pkt' is not a standalone token in 'sent_pkt', so no match expected.
        assert "pkt" not in result

    def test_underscore_prefix_identifier(self):
        result = extract_state_var_references_text(
            "_internal_state(X)", {"_internal_state"}
        )
        assert result == ["_internal_state"]

    def test_numeric_suffix_identifier(self):
        result = extract_state_var_references_text("pkt_num0(X)", {"pkt_num0"})
        assert result == ["pkt_num0"]

    def test_preserves_first_seen_order(self):
        """Result order follows the order of first appearance in the text."""
        result = extract_state_var_references_text(
            "beta(X) & alpha(Y) & gamma(Z)",
            {"alpha", "beta", "gamma"},
        )
        assert result == ["beta", "alpha", "gamma"]

    def test_a_name_and_its_field_are_one_reference(self):
        """'sent_pkt' alone and as the prefix of 'sent_pkt.src' appears once."""
        result = extract_state_var_references_text(
            "sent_pkt(X) & sent_pkt.src(Y)", {"sent_pkt"}
        )
        assert result == ["sent_pkt"]

    def test_the_whole_name_wins_over_its_parts(self):
        """Only the whole match is returned, though its prefix and its end are known."""
        result = extract_state_var_references_text(
            "frame.ack.sent_pkt(C, N)",
            {"frame.ack.sent_pkt", "frame", "sent_pkt"},
        )
        assert result == ["frame.ack.sent_pkt"]

    def test_a_whole_name_and_its_last_part_in_separate_tokens(self):
        """Full dotted path and plain occurrence as separate tokens are both found.

        When the full dotted path and a plain occurrence both appear as
        separate tokens, both are included in the result.
        """
        result = extract_state_var_references_text(
            "frame.ack.sent_pkt(C, N) & sent_pkt(X)",
            {"frame.ack.sent_pkt", "sent_pkt"},
        )
        assert "frame.ack.sent_pkt" in result
        assert "sent_pkt" in result


@pytest.mark.parametrize(
    ("name", "known", "found"),
    [
        ("m[k]", {"m", "k"}, "m"),
        ("m[k.l].fld", {"m", "k", "fld"}, "m"),
        ("a.m[k].fld", {"a", "a.m"}, "a.m"),
        ("m[n[k]].fld", {"m", "n"}, "m"),
        # A declared name with brackets is the longer one.
        ("m[k.l].fld", {"m", "m[k.l]"}, "m[k.l]"),
        ("m[k].fld", {"m[k].fld", "m"}, "m[k].fld"),
        ("m[k].fld", {"k", "fld", "m[j]"}, None),
        ("fml:m[k]", {"m", "k"}, None),
        ("m[k", {"k"}, None),
    ],
)
def test_a_name_with_brackets_is_cut_step_by_step(name, known, found):
    assert match_state_var(name, known) == found
