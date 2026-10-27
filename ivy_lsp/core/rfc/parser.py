"""RFC text parser: section detection and requirement extraction."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List


@dataclass
class RfcSection:
    """A section extracted from an RFC document."""

    number: str  # e.g. "4.1", or an appendix "A.1"
    title: str  # e.g. "Stream Types and Identifiers"
    start_line: int  # 0-based line index
    text: str = ""  # full section text content


@dataclass
class ParsedRfc:
    """Result of parsing an RFC document into sections."""

    sections: List[RfcSection] = field(default_factory=list)
    title: str = ""
    rfc_number: str = ""


# Section header patterns, each matched on the raw line, so a heading starts at column 0
# Matches lines like "4.1.  Stream Types and Identifiers" and "1. Purpose"
_SECTION_RE = re.compile(r"^(\d+(?:\.\d+)*)\.\s+(\S.*)$")

# Matches "Appendix A.  Title" (section "A") and "Appendix F.1.  Title" (section "F.1")
_APPENDIX_RE = re.compile(r"^Appendix\s+([A-Z](?:\.\d+)*)\.\s+(\S.*)$")

# Matches "A.1.  Title" and "A.1.1.  Title"
_APPENDIX_SUBSECTION_RE = re.compile(r"^([A-Z](?:\.\d+)+)\.\s+(\S.*)$")

# ASCII art / table border patterns to reject
_ASCII_ART_RE = re.compile(r"^[\s\-+|=*#_]{5,}$")

# RFC title line pattern (e.g. "RFC 9000  QUIC: ...")
_RFC_TITLE_RE = re.compile(r"RFC\s*(\d+)\s")

# RFC Editor pagination: every page ends with a footer line terminating in
# "[Page N]", then a form feed, then a header line naming the RFC. A footer or
# header line is page furniture: it never ends a section, and clean_rfc_text
# closes it out of a section's text.
PAGE_FOOTER_RE = re.compile(r"^.*\[Page \d+\][ \t]*$", re.MULTILINE)
PAGE_HEADER_RE = re.compile(r"^RFC\s+\d+[ \t]{2,}\S.*$", re.MULTILINE)

# A line-end split: a run of letters and digits, then "-" as the line's last
# character, then the next line's indent before the text it goes on with.
# Group 1 is the run before the hyphen, group 2 the run after the indent.
_LINE_END_SPLIT_RE = re.compile(r"([^\W_]+)-\n[ \t]*(?=([^\W_]*))(?=\S)")


def _is_page_furniture(line: str) -> bool:
    """Check if *line* is a page footer, a running header or a form-feed line."""
    bare = line.replace("\f", "")
    if not bare.strip():
        return "\f" in line
    return bool(PAGE_FOOTER_RE.match(bare) or PAGE_HEADER_RE.match(bare))


def _close_page_breaks(text: str) -> str:
    """Close every run of page furniture and blank lines in *text*.

    A run becomes one blank line when the last line before it ends with ".",
    ":" or ";", and one line break otherwise; at either end of the text it
    goes. A form feed left inside a line of text is dropped.
    """
    lines = text.split("\n")
    kept: list[str] = []
    i = 0
    while i < len(lines):
        if not _is_page_furniture(lines[i]):
            kept.append(lines[i].replace("\f", ""))
            i += 1
            continue
        while kept and not kept[-1].strip():
            kept.pop()
        while i < len(lines) and (not lines[i].strip() or _is_page_furniture(lines[i])):
            i += 1
        if kept and i < len(lines) and kept[-1].rstrip().endswith((".", ":", ";")):
            kept.append("")
    return "\n".join(kept)


def _written_closed_only(before: str, after: str, document: str) -> bool:
    """Check if *document* writes *before* + *after* closed and never hyphenated.

    Case is ignored; a closed form must not follow a letter, a digit or "-",
    and neither form may run on into a letter or a digit.
    """
    closed = re.search(
        rf"(?<![^\W_])(?<!-){re.escape(before + after)}(?![^\W_])",
        document,
        re.IGNORECASE,
    )
    if closed is None:
        return False
    hyphenated = re.search(
        rf"(?<![^\W_]){re.escape(before)}-{re.escape(after)}(?![^\W_])",
        document,
        re.IGNORECASE,
    )
    return hyphenated is None


def clean_rfc_text(text: str, document: str | None = None) -> str:
    """Close the page breaks in an RFC text and rejoin its line-end splits.

    A page break -- the page furniture (the footer ending "[Page N]", the form
    feed and the running header) with the blank lines around it -- becomes one
    blank line when the last line before it ends with ".", ":" or ";", and one
    line break otherwise; at either end of the text it goes. A run of blank
    lines and furniture that holds no footer closes the same way.

    Then every line-end split -- a letter or digit, "-" as the line's last
    character, and a next line that holds text -- loses its line break and the
    next line's indent. Its hyphen goes too only when *document* writes the
    word closed and never hyphenated on one line, case ignored. A dash or a
    figure's rule line at a line's end is no split. Cleaning a cleaned text
    changes nothing.

    Args:
        text: An RFC text, such as a section's lines joined by line breaks.
        document: The text the one-line forms are read from: the whole RFC
            for one of its sections; *text* itself when omitted.

    Returns:
        The cleaned text.
    """
    forms = text if document is None else document

    def rejoin(split: re.Match[str]) -> str:
        before, after = split.group(1), split.group(2)
        if after and _written_closed_only(before, after, forms):
            return before
        return before + "-"

    return _LINE_END_SPLIT_RE.sub(rejoin, _close_page_breaks(text))


def _is_valid_section_title(title: str) -> bool:
    """Check if a candidate section title looks like a real title."""
    # Reject if it's too short or all digits
    stripped = title.strip()
    if len(stripped) < 2:
        return False
    if stripped.isdigit():
        return False
    # Reject if it looks like a figure/table reference
    if stripped.startswith("Figure") or stripped.startswith("Table"):
        return False
    return True


def _is_blank(lines: list[str], i: int) -> bool:
    """Check if line *i* is blank; a line past either end of the text is blank."""
    return i < 0 or i >= len(lines) or lines[i].strip() == ""


def parse_rfc_text(text: str) -> ParsedRfc:
    """Parse RFC text into sections.

    A heading is read on the raw line, so it starts at column 0, and it follows
    a blank line; the edges of the text count as blank lines. A heading is one of:

    1. a numbered heading, such as "4.1.  Title" or "1. Title", whose title is
       not too short and not a figure or table reference;
    2. an appendix heading, "Appendix A.  Title", "Appendix F.1.  Title" or
       "A.1.  Title", which makes section "A", "F.1" or "A.1";
    3. an unnumbered heading, such as "Security Considerations": a line between
       blank lines that matches neither form above and is not page furniture.
       It ends the section before it and starts none, so back matter is in no
       section, as front matter is.

    An ASCII art line is never a heading, and a numbered line whose title fails
    the title check is body text. A section's text runs from the line after its
    heading to the next heading, cleaned by clean_rfc_text against the whole
    RFC: no page furniture, and its line-end splits rejoined.

    Args:
        text: The RFC's plain text.

    Returns:
        The RFC's number and title, read from its first lines, and its numbered
        and appendix sections in document order.
    """
    lines = text.split("\n")
    result = ParsedRfc()

    # Try to extract RFC number from first few lines
    for line in lines[:20]:
        m = _RFC_TITLE_RE.search(line)
        if m:
            result.rfc_number = m.group(1)
            # Use the rest of the line as title
            title_part = line[m.end() :].strip()
            if title_part:
                result.title = title_part
            break

    # Collect headings; an unnumbered heading has no number and makes no section
    headings: list[tuple[int, str | None, str]] = []  # (line_idx, number, title)
    for i, line in enumerate(lines):
        # Signal: a heading starts at column 0
        if not line or line[0].isspace():
            continue

        # Skip ASCII art
        if _ASCII_ART_RE.match(line.strip()):
            continue

        # Signal: blank line before header
        if not _is_blank(lines, i - 1):
            continue

        m = _SECTION_RE.match(line)
        if m:
            title = m.group(2).strip()
            if _is_valid_section_title(title):
                headings.append((i, m.group(1), title))
            continue

        m = _APPENDIX_RE.match(line) or _APPENDIX_SUBSECTION_RE.match(line)
        if m:
            headings.append((i, m.group(1), m.group(2).strip()))
            continue

        # Signal: an unnumbered heading stands between blank lines and is not
        # page furniture
        if not _is_blank(lines, i + 1):
            continue
        if PAGE_FOOTER_RE.match(line) or PAGE_HEADER_RE.match(line):
            continue
        headings.append((i, None, line.strip()))

    # Build sections with text content
    for idx, (line_idx, number, title) in enumerate(headings):
        if number is None:
            continue

        # Section text extends until the next heading, of any kind
        if idx + 1 < len(headings):
            end_line = headings[idx + 1][0]
        else:
            end_line = len(lines)

        # Extract section text (skip the header line itself), cleaned against
        # the whole RFC
        section_lines = lines[line_idx + 1 : end_line]
        section_text = clean_rfc_text("\n".join(section_lines), text).strip()

        result.sections.append(
            RfcSection(
                number=number,
                title=title,
                start_line=line_idx,
                text=section_text,
            )
        )

    return result


def get_section_text(parsed: ParsedRfc, section_numbers: list[str]) -> str:
    """Extract text from specific sections of a parsed RFC.

    Args:
        parsed: A ParsedRfc from parse_rfc_text()
        section_numbers: List of section numbers to include (e.g. ["4", "4.1"])

    Returns:
        Combined text from matching sections.
    """
    parts: list[str] = []
    for section in parsed.sections:
        for requested in section_numbers:
            # Match exact or prefix (e.g. "4" matches "4", "4.1", "4.2")
            if section.number == requested or section.number.startswith(
                requested + "."
            ):
                parts.append(section.text)
                break
    return "\n\n".join(parts)
