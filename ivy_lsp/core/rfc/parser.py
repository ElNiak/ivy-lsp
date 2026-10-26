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
# header line is page furniture: it never ends a section, and the analyzer
# strips it before joining a section's lines.
PAGE_FOOTER_RE = re.compile(r"^.*\[Page \d+\][ \t]*$", re.MULTILINE)
PAGE_HEADER_RE = re.compile(r"^RFC\s+\d+[ \t]{2,}\S.*$", re.MULTILINE)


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
    heading to the next heading.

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

        # Extract section text (skip the header line itself)
        section_lines = lines[line_idx + 1 : end_line]
        section_text = "\n".join(section_lines).strip()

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
