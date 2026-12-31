# tests/test_rfc_analyzer.py
"""Tests for RFC structured analyzer."""

from ivy_lsp.core.rfc.analyzer import RfcAnalyzer
from ivy_lsp.core.rfc.parser import RfcSection

RFC_SECTION_TEXT = """\
   A BGP speaker MUST NOT allow a TCP connection to be configured for a
   remote peer if it already has an established connection to that peer.

   If a BGP speaker receives a connection request and it is not in the
   Idle state, it SHOULD reject the connection attempt.

   Implementations MAY impose additional restrictions on the use of
   this field.  See Section 6.3 for more details.

   As described in [RFC1771], the Hold Time MUST be either zero or at
   least three seconds.
"""

CROSS_REF_TEXT = """\
   The UPDATE message (see Section 4.3) is used to transfer routing
   information between BGP peers.  As defined in RFC 1771, the message
   format has changed.  Refer to [RFC4456] Section 2.1 for route
   reflection procedures.
"""


class TestNormativeExtraction:
    def setup_method(self):
        self.analyzer = RfcAnalyzer()

    def test_extracts_must(self):
        section = RfcSection(
            number="6.2", title="Test", start_line=0, text=RFC_SECTION_TEXT
        )
        stmts = self.analyzer.extract_normative_statements(section, rfc="rfc4271")
        keywords = [s.keyword for s in stmts]
        assert "MUST NOT" in keywords
        assert "MUST" in keywords

    def test_extracts_should(self):
        section = RfcSection(
            number="6.2", title="Test", start_line=0, text=RFC_SECTION_TEXT
        )
        stmts = self.analyzer.extract_normative_statements(section, rfc="rfc4271")
        keywords = [s.keyword for s in stmts]
        assert "SHOULD" in keywords

    def test_extracts_may(self):
        section = RfcSection(
            number="6.2", title="Test", start_line=0, text=RFC_SECTION_TEXT
        )
        stmts = self.analyzer.extract_normative_statements(section, rfc="rfc4271")
        keywords = [s.keyword for s in stmts]
        assert "MAY" in keywords

    def test_tag_matches_section(self):
        section = RfcSection(
            number="6.2", title="Test", start_line=0, text=RFC_SECTION_TEXT
        )
        stmts = self.analyzer.extract_normative_statements(section, rfc="rfc4271")
        for stmt in stmts:
            assert stmt.tag == "rfc4271:6.2"

    def test_deduplicates_multi_keyword_sentence(self):
        text = "A sender MUST NOT send and SHOULD NOT accept invalid frames."
        section = RfcSection(number="3.1", title="Test", start_line=0, text=text)
        stmts = self.analyzer.extract_normative_statements(section, rfc="rfc9000")
        texts = [s.text for s in stmts]
        assert len([t for t in texts if "invalid frames" in t]) == 1

    def test_handles_line_wrapped_sentences(self):
        text = "   The implementation\n   MUST handle this\n   correctly."
        section = RfcSection(number="2.0", title="Test", start_line=0, text=text)
        stmts = self.analyzer.extract_normative_statements(section, rfc="rfc9000")
        assert len(stmts) == 1
        assert "MUST" in stmts[0].keyword

    def test_empty_section(self):
        section = RfcSection(number="1.0", title="Test", start_line=0, text="")
        stmts = self.analyzer.extract_normative_statements(section, rfc="rfc9000")
        assert stmts == []


class TestNotRecommended:
    """``NOT RECOMMENDED`` is SHOULD NOT's synonym, never ``RECOMMENDED``.

    RFC 2119 section 4; ``RECOMMENDED`` is its opposite.
    """

    @staticmethod
    def _keywords(text: str) -> list[str]:
        section = RfcSection(number="9.1", title="Test", start_line=0, text=text)
        stmts = RfcAnalyzer().extract_normative_statements(section, rfc="rfc9999")
        return [s.keyword for s in stmts]

    def test_not_recommended_reads_whole(self):
        keywords = self._keywords("It is NOT RECOMMENDED that a peer reuse the key.")
        assert keywords == ["NOT RECOMMENDED"]

    def test_not_recommended_outranks_a_positive_keyword(self):
        # Every negative ranks above every positive, as SHOULD NOT above MUST.
        keywords = self._keywords(
            "A sender MUST pad, and short pads are NOT RECOMMENDED."
        )
        assert keywords == ["NOT RECOMMENDED"]

    def test_recommended_alone_still_reads_recommended(self):
        keywords = self._keywords("It is RECOMMENDED that a peer rotate the key.")
        assert keywords == ["RECOMMENDED"]


class TestCrossReferenceExtraction:
    def setup_method(self):
        self.analyzer = RfcAnalyzer()

    def test_same_document_section_ref(self):
        section = RfcSection(
            number="4.1", title="Test", start_line=0, text=CROSS_REF_TEXT
        )
        refs = self.analyzer.extract_cross_references(section)
        section_refs = [
            r for r in refs if r.target_rfc is None and r.target_section == "4.3"
        ]
        assert len(section_refs) == 1

    def test_bare_rfc_mention(self):
        section = RfcSection(
            number="4.1", title="Test", start_line=0, text=CROSS_REF_TEXT
        )
        refs = self.analyzer.extract_cross_references(section)
        bare_refs = [
            r for r in refs if r.target_rfc == "rfc1771" and r.target_section is None
        ]
        assert len(bare_refs) >= 1

    def test_rfc_with_section(self):
        section = RfcSection(
            number="4.1", title="Test", start_line=0, text=CROSS_REF_TEXT
        )
        refs = self.analyzer.extract_cross_references(section)
        full_refs = [
            r for r in refs if r.target_rfc == "rfc4456" and r.target_section == "2.1"
        ]
        assert len(full_refs) == 1

    def test_empty_section(self):
        section = RfcSection(number="1.0", title="Test", start_line=0, text="")
        refs = self.analyzer.extract_cross_references(section)
        assert refs == []


# Verbatim from RFC 4271 §4.2 (rfc4271.txt:722-737), the page-13/14 boundary.
# A normative sentence is split across the break, with the RFC Editor page
# footer, a form feed, and the page header interposed.
PAGE_BREAK_TEXT = """\
         Hold Time MUST be either zero or at least three seconds.  An
         implementation MAY reject connections on the basis of the Hold




Rekhter, et al.             Standards Track                    [Page 13]
\f
RFC 4271                         BGP-4                      January 2006


         Time.  The calculated value indicates the maximum number of
         seconds that may elapse between the receipt of successive
         KEEPALIVE and/or UPDATE messages from the sender.
"""


class TestPageFurniture:
    r"""Page footers, headers, and form feeds must not enter statement text.

    `_join_lines` collapses `\n\s+`, and `\s` matches newlines, so the blank
    run around a page break folds the footer inline. The sentence splitter then
    breaks at the footer's "et al." (period + capital) and truncates the real
    sentence.
    """

    def setup_method(self):
        self.analyzer = RfcAnalyzer()

    def _statements(self):
        section = RfcSection(
            number="4.2",
            title="OPEN Message Format",
            start_line=0,
            text=PAGE_BREAK_TEXT,
        )
        return self.analyzer.extract_normative_statements(section, rfc="rfc4271")

    def test_sentence_survives_the_page_break(self):
        may = [s for s in self._statements() if s.keyword == "MAY"]
        assert len(may) == 1
        assert may[0].text == (
            "An implementation MAY reject connections on the basis of the " "Hold Time."
        )

    def test_no_page_furniture_leaks_into_any_statement(self):
        for stmt in self._statements():
            for junk in ("Rekhter", "[Page", "Standards Track", "January 2006", "\f"):
                assert junk not in stmt.text, f"{junk!r} leaked into {stmt.text!r}"

    def test_preceding_sentence_still_extracted(self):
        must = [s for s in self._statements() if s.keyword == "MUST"]
        assert any(
            s.text == "Hold Time MUST be either zero or at least three seconds."
            for s in must
        )


class TestLineEndSplits:
    """A statement rejoins a word its section splits at a line-end hyphen."""

    def test_a_bare_snippet_reads_its_one_line_forms_from_itself(self):
        # A caller's snippet is the only document at hand: it writes "Subcode",
        # so the split closes. A running header with no footer, as a snippet
        # copied across a page top may hold, is page furniture all the same.
        section = RfcSection(
            number="4.5",
            title="",
            start_line=0,
            text=(
                "   The Error Sub-\n"
                "   code field MUST be set\n"
                "\n"
                "RFC 4271                         BGP-4"
                "                      January 2006\n"
                "\n"
                "   to zero.  Each Subcode is defined below.\n"
            ),
        )
        stmts = RfcAnalyzer().extract_normative_statements(section, rfc="rfc4271")
        assert [s.text for s in stmts] == [
            "The Error Subcode field MUST be set to zero."
        ]
