"""An RFC annotation must annotate something, not merely mention a requirement.

The scan was lexical: any ``[rfcNNNN:X.Y]`` anywhere in a file counted as full
coverage of that requirement, including inside a ``#`` comment. So *documenting*
a requirement covered it. Measured on quic 2026-09-08: the entire tree held
three ``[rfc9000:`` occurrences, all in comments written to record that
``[rfc9000:19.8.2]`` is **untestable**, and the tool reported those exact two
requirements as covered -- a comment-only commit moved coverage 0/111 -> 2/111.

Two shapes now qualify, because bgp uses both::

    require header_length > 0; # [rfc4271:4.1:length]     tag on a code line
    # [rfc4271:6.8.1] close-one: speakers MUST close ...  tag leads its comment

and a tag reached part-way through a sentence does not. Requiring the tag to sit
on the code line was measured too strict: it drops 13 bgp requirements whose
annotation is written on the line above the check.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

IVY_ROOT = Path(__file__).resolve().parent.parent
if str(IVY_ROOT) not in sys.path:
    sys.path.insert(0, str(IVY_ROOT))

from ivy_lsp.core.semantic.rfc_annotations import (  # noqa: E402
    parse_file_rfc_annotations,
)

pytestmark = pytest.mark.unit


def _tags(source: str) -> list[str]:
    out: list[str] = []
    for a in parse_file_rfc_annotations(source, "f.ivy"):
        out.extend(a.tags)
    return out


class TestCounted:
    def test_tag_on_a_code_line(self):
        src = (
            "#lang ivy1.7\naction a = {\n    require x > 0; # [rfc4271:4.1:length]\n}\n"
        )
        assert "rfc4271:4.1:length" in _tags(src)

    def test_tag_leading_its_own_comment(self):
        """The bgp corpus writes many annotations on the line above the check."""
        src = (
            "#lang ivy1.7\n"
            "# [rfc4271:6.8.1] close-one: speakers MUST close one connection.\n"
            "action a = {\n    require x > 0;\n}\n"
        )
        assert "rfc4271:6.8.1" in _tags(src)

    def test_assignment_line_counts_as_code(self):
        src = "#lang ivy1.7\naction a = {\n    m.marker := ones; # [rfc4271:4.1:marker]\n}\n"
        assert "rfc4271:4.1:marker" in _tags(src)


class TestNotCounted:
    def test_tag_cited_mid_sentence_is_prose(self):
        src = (
            "#lang ivy1.7\n"
            '# connections" [rfc4271:6.8.3] is exercisable non-trivially with N=2\n'
            "action a = {\n    require x > 0;\n}\n"
        )
        assert "rfc4271:6.8.3" not in _tags(src)

    def test_documenting_a_requirement_as_untestable_does_not_cover_it(self):
        """The quic regression, verbatim in shape."""
        src = (
            "#lang ivy1.7\n"
            "#   1. Offset is a varint, and [rfc9000:16] Table 4 caps it.\n"
            "#      Making [rfc9000:19.8.2] genuinely testable requires model changes.\n"
        )
        got = _tags(src)
        assert "rfc9000:19.8.2" not in got
        assert "rfc9000:16" not in got

    def test_tag_inside_a_native_block(self):
        """Embedded C++ is not Ivy code, so a tag in it annotates nothing."""
        src = (
            "#lang ivy1.7\n"
            "object o = {\n"
            "    <<< impl\n"
            "    // [rfc4271:4.1:length] mirrored from the spec\n"
            "    >>>\n"
            "}\n"
        )
        assert "rfc4271:4.1:length" not in _tags(src)

    def test_a_blank_or_prose_only_file_yields_nothing(self):
        src = "#lang ivy1.7\n# See [rfc4271:1.1] for the identifier rules.\n"
        assert _tags(src) == []


class TestPositionsAreStillReported:
    def test_annotation_carries_its_line(self):
        src = (
            "#lang ivy1.7\naction a = {\n    require x > 0; # [rfc4271:4.1:length]\n}\n"
        )
        anns = parse_file_rfc_annotations(src, "f.ivy")
        assert len(anns) == 1
        assert anns[0].line == 2
        assert anns[0].file == "f.ivy"
