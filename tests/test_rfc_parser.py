"""Tests for RFC text parser."""

from ivy_lsp.core.rfc.parser import RfcSection, get_section_text, parse_rfc_text

SAMPLE_RFC = """\
RFC 9000  QUIC: A UDP-Based Multiplexed Transport

Abstract

   This document defines QUIC transport protocol.

1.  Introduction

   QUIC is a new transport protocol.

2.  Streams

   Streams in QUIC provide a lightweight, ordered byte-stream
   abstraction to an application.

2.1.  Stream Types and Identifiers

   Endpoints MUST NOT exceed the limit set by its peer.

2.2.  Sending and Receiving Data

   Endpoints SHOULD use flow control mechanisms.

3.  Flow Control

   A sender MAY choose to limit the rate at which it sends data.
"""


class TestParseRfcText:
    def test_detects_rfc_number(self):
        result = parse_rfc_text(SAMPLE_RFC)
        assert result.rfc_number == "9000"

    def test_detects_sections(self):
        result = parse_rfc_text(SAMPLE_RFC)
        numbers = [s.number for s in result.sections]
        assert "1" in numbers
        assert "2" in numbers
        assert "2.1" in numbers
        assert "2.2" in numbers
        assert "3" in numbers

    def test_section_titles(self):
        result = parse_rfc_text(SAMPLE_RFC)
        by_num = {s.number: s for s in result.sections}
        assert "Introduction" in by_num["1"].title
        assert "Streams" in by_num["2"].title
        assert "Stream Types" in by_num["2.1"].title

    def test_section_text_content(self):
        result = parse_rfc_text(SAMPLE_RFC)
        by_num = {s.number: s for s in result.sections}
        assert "MUST NOT exceed" in by_num["2.1"].text

    def test_empty_input(self):
        result = parse_rfc_text("")
        assert result.sections == []
        assert result.rfc_number == ""

    def test_no_sections(self):
        result = parse_rfc_text("Just some plain text\nwith no sections.")
        assert result.sections == []


class TestGetSectionText:
    def test_exact_section(self):
        parsed = parse_rfc_text(SAMPLE_RFC)
        text = get_section_text(parsed, ["2.1"])
        assert "MUST NOT exceed" in text
        assert "flow control" not in text.lower()

    def test_prefix_section(self):
        """Requesting section "2" should include 2, 2.1, and 2.2."""
        parsed = parse_rfc_text(SAMPLE_RFC)
        text = get_section_text(parsed, ["2"])
        assert "Streams" in text or "lightweight" in text
        assert "MUST NOT exceed" in text
        assert "flow control" in text.lower()

    def test_multiple_sections(self):
        parsed = parse_rfc_text(SAMPLE_RFC)
        text = get_section_text(parsed, ["1", "3"])
        assert "new transport" in text.lower()
        assert "MAY choose" in text

    def test_nonexistent_section(self):
        parsed = parse_rfc_text(SAMPLE_RFC)
        text = get_section_text(parsed, ["99"])
        assert text == ""


class TestAsciiArtRejection:
    def test_table_borders_not_sections(self):
        text = """\
1.  Introduction

   Some text here.

+--------+--------+--------+
| Header | Header | Header |
+--------+--------+--------+

2.  Next Section

   More text.
"""
        result = parse_rfc_text(text)
        numbers = [s.number for s in result.sections]
        assert "1" in numbers
        assert "2" in numbers
        # No spurious sections from table borders
        assert len(result.sections) == 2


def _sections(text: str) -> dict[str, RfcSection]:
    sections = parse_rfc_text(text).sections
    numbers = [s.number for s in sections]
    assert len(numbers) == len(set(numbers)), f"a section number twice: {numbers}"
    return {s.number: s for s in sections}


class TestNumberedHeadings:
    """A numbered heading starts at column 0, after a blank line."""

    def test_indented_list_item_is_no_section(self):
        text = """\
1.  Introduction

   Intro text.

2.  Procedure

   A sender takes these steps:

   5.  Send the fifth packet.

3.  Next

   Next text.
"""
        by_num = _sections(text)
        assert list(by_num) == ["1", "2", "3"]
        assert "5.  Send the fifth packet." in by_num["2"].text

    def test_table_of_contents_is_no_section(self):
        text = """\
Table of Contents

   1.  Introduction  . . . . . . . . . . . . . . . . . . . . . . .   2
   2.  Rules . . . . . . . . . . . . . . . . . . . . . . . . . . .   3

1.  Introduction

   Real introduction text.

2.  Rules

   Real rules text.
"""
        sections = parse_rfc_text(text).sections
        assert [s.number for s in sections] == ["1", "2"]
        assert sections[0].title == "Introduction"
        assert sections[0].text == "Real introduction text."

    def test_single_space_heading_is_a_section(self):
        text = """\
1. Purpose

   Purpose text.

2. Overview

   Overview text.
"""
        by_num = _sections(text)
        assert list(by_num) == ["1", "2"]
        assert by_num["1"].text == "Purpose text."

    def test_heading_numbered_below_the_one_before_is_a_section(self):
        text = """\
2.  Second

   Second text.

1.  First

   First text.
"""
        assert list(_sections(text)) == ["2", "1"]

    def test_figure_title_is_no_section(self):
        text = """\
1.  Introduction

   Intro text.

2.  Figure 3 shows the layout
   of the message.

3.  Next

   Next text.
"""
        assert list(_sections(text)) == ["1", "3"]

    def test_heading_after_a_non_blank_line_is_no_section(self):
        text = """\
1.  Introduction

   Intro text, which ends a line
2.  Not a heading

   More text.
"""
        assert list(_sections(text)) == ["1"]


class TestAppendixHeadings:
    """A lettered appendix heading makes a section such as A, A.1 or F.1."""

    TEXT = """\
1.  Introduction

   Intro text.

2.  Last Section

   Last numbered text.

Appendix A.  First Appendix

   Appendix A text.

A.1.  Nested Part

   Nested text.

Appendix F.  Recommendations

   Recommendations text.

Appendix F.1.  Spelled Out

   Spelled-out text.
"""

    def test_appendix_headings_make_sections(self):
        by_num = _sections(self.TEXT)
        assert list(by_num) == ["1", "2", "A", "A.1", "F", "F.1"]
        assert by_num["A.1"].title == "Nested Part"
        assert by_num["F.1"].title == "Spelled Out"
        assert by_num["F.1"].text == "Spelled-out text."

    def test_last_numbered_section_ends_at_the_first_appendix(self):
        assert _sections(self.TEXT)["2"].text == "Last numbered text."

    def test_appendix_request_takes_its_subsections(self):
        text = get_section_text(parse_rfc_text(self.TEXT), ["A"])
        assert "Appendix A text." in text
        assert "Nested text." in text
        assert "Recommendations text." not in text


class TestUnnumberedHeadings:
    """An unnumbered column-0 heading between blank lines ends the section before it."""

    def test_back_matter_ends_the_last_section(self):
        text = """\
1.  Introduction

   Intro text.

2.  Last Section

   Last numbered text.

Security Considerations

   Security text.

Authors' Addresses

   Someone
"""
        result = parse_rfc_text(text)
        by_num = {s.number: s for s in result.sections}
        assert list(by_num) == ["1", "2"]
        assert by_num["2"].text == "Last numbered text."
        assert not any("Security text." in s.text for s in result.sections)
        assert not any("Someone" in s.text for s in result.sections)

    def test_page_furniture_does_not_end_a_section(self):
        text = """\
1.  Introduction

   First page text.

Author                      Standards Track                     [Page 1]
\f
RFC 9999                    Test Protocol                   October 2026

   Second page text.

2.  Next

   Next text.
"""
        by_num = _sections(text)
        assert list(by_num) == ["1", "2"]
        assert "Second page text." in by_num["1"].text

    def test_ascii_art_line_does_not_end_a_section(self):
        text = """\
1.  Introduction

   Intro text.

+---------+

   After the border.

2.  Next

   Next text.
"""
        by_num = _sections(text)
        assert list(by_num) == ["1", "2"]
        assert "After the border." in by_num["1"].text

    def test_numbered_line_failing_the_title_check_does_not_end_a_section(self):
        text = """\
1.  Introduction

   Intro text.

2.  Figure 3

   After the figure.

3.  Next

   Next text.
"""
        by_num = _sections(text)
        assert list(by_num) == ["1", "3"]
        assert "After the figure." in by_num["1"].text


# A page break as the RFC Editor writes it: blank lines, the footer, the form
# feed on a line of its own, the running header, blank lines.
_PAGE_BREAK = """




Author                      Standards Track                     [Page 1]
\f
RFC 9999                    Test Protocol                   October 2026


"""


def _served(body: str) -> str:
    """Section 1's text in a two-section RFC whose section 1 holds *body*."""
    text = "1.  Introduction\n\n" + body + "\n2.  Next\n\n   Next text.\n"
    return _sections(text)["1"].text


class TestSectionTextCleaning:
    """A section's text drops page furniture and rejoins line-end splits.

    A page break closes to one line break, or to one blank line after a line
    ending in ".", ":" or ";"; at the end of a text it goes. A word split at a
    line-end hyphen loses its line break and the next line's indent, and keeps
    its hyphen unless the RFC writes the word closed and never hyphenated. A
    dash or a figure's rule line at a line's end keeps its line break.
    """

    def test_a_split_before_a_lowercase_letter_keeps_its_hyphen(self):
        # The RFC writes the word hyphenated too, so it is not closed although
        # it also writes it closed once.
        text = _served(
            "   Each lower-\n"
            "   numbered peer wins.  A lower-numbered peer is a lowernumbered\n"
            "   peer.\n"
        )
        assert text.startswith("Each lower-numbered peer wins.")

    def test_a_split_before_an_uppercase_letter_is_rejoined(self):
        text = _served("   An If-\n   Unmodified request is refused.\n")
        assert text == "An If-Unmodified request is refused."

    def test_a_split_before_a_digit_is_rejoined(self):
        text = _served("   The SHA-\n   256 hash is used.\n")
        assert text == "The SHA-256 hash is used."

    def test_an_unattested_compound_keeps_its_hyphen(self):
        text = _served("   An ACK-\n   only packet is sent.\n")
        assert text == "An ACK-only packet is sent."

    def test_a_double_dash_keeps_its_line_break(self):
        text = _served("   The value is zero--\n   that is, unset.\n")
        assert text == "The value is zero--\n   that is, unset."

    def test_a_spaced_dash_keeps_its_line_break(self):
        text = _served("   It is a matter of security -\n   CCS included.\n")
        assert text == "It is a matter of security -\n   CCS included."

    def test_a_figure_rule_line_keeps_its_line_break(self):
        text = _served("   | Type |\n   --------\n   Figure 1\n")
        assert text == "| Type |\n   --------\n   Figure 1"

    def test_a_page_break_between_paragraphs_closes_to_one_blank_line(self):
        text = _served("   First paragraph." + _PAGE_BREAK + "   Second paragraph.\n")
        assert text == "First paragraph.\n\n   Second paragraph."

    def test_a_split_on_a_pages_last_line_is_rejoined_across_the_break(self):
        text = _served("   Each lower-" + _PAGE_BREAK + "   numbered peer wins.\n")
        assert text == "Each lower-numbered peer wins."
        # Without the page break, the blank line ends a paragraph: no split.
        text = _served("   Each lower-\n\n   numbered peer wins.\n")
        assert text == "Each lower-\n\n   numbered peer wins."

    def test_cleaning_twice_equals_cleaning_once(self):
        from ivy_lsp.core.rfc.parser import clean_rfc_text

        raw = (
            "   Each lower-"
            + _PAGE_BREAK
            + "   numbered peer.  The error sub-\n   code; the Subcode.\n"
            + "   The value is zero--\n   that is, unset.\n"
        )
        once = clean_rfc_text(raw)
        assert clean_rfc_text(once) == once
        assert clean_rfc_text(once, raw) == once
