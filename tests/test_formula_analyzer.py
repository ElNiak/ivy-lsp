"""Tests for ivy_lsp.core.analysis.formula_analyzer module.

Covers text-based extraction (extract_state_var_references_text).
"""

from __future__ import annotations

from ivy_lsp.core.analysis.formula_analyzer import extract_state_var_references_text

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

    # 7. Suffix segment matching: known_vars has "sent_pkt", formula has
    #    "frame.ack.sent_pkt" -- the function should match via suffix.
    def test_suffix_segment_matching(self):
        result = extract_state_var_references_text(
            "frame.ack.sent_pkt(C, N)", {"sent_pkt"}
        )
        assert "sent_pkt" in result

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

    def test_suffix_middle_segment_matching(self):
        """Known 'ack.sent_pkt' matches middle-to-end suffix of 'frame.ack.sent_pkt'.

        Suffix matching allows inner segments to match against longer dotted paths.
        """
        result = extract_state_var_references_text(
            "frame.ack.sent_pkt(C, N)", {"ack.sent_pkt"}
        )
        assert "ack.sent_pkt" in result

    def test_individual_part_matching(self):
        """Each individual dotted segment is also checked against known_vars."""
        result = extract_state_var_references_text(
            "frame.ack.sent_pkt(C, N)", {"frame"}
        )
        assert "frame" in result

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

    def test_both_full_and_suffix_deduplication(self):
        """Duplicate matches from standalone and suffix are deduplicated.

        If 'sent_pkt' appears both as a standalone token and as a suffix
        of 'frame.sent_pkt', it should only appear once.
        """
        result = extract_state_var_references_text(
            "sent_pkt(X) & frame.sent_pkt(Y)", {"sent_pkt"}
        )
        assert result == ["sent_pkt"]

    def test_full_dotted_and_suffix_both_in_known_vars(self):
        """Full dotted path match triggers continue, skipping suffix processing.

        When the full dotted path matches as a token, the `continue`
        statement skips suffix and individual-part processing.  So only the
        full match is returned even though 'sent_pkt' is also in known_vars.
        """
        result = extract_state_var_references_text(
            "frame.ack.sent_pkt(C, N)",
            {"frame.ack.sent_pkt", "sent_pkt"},
        )
        # Full match triggers `continue`, so suffix 'sent_pkt' is NOT reached
        assert result == ["frame.ack.sent_pkt"]

    def test_full_dotted_and_suffix_in_separate_tokens(self):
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
