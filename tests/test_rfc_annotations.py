"""Tests for RFC annotation parsing and manifest loading."""

import builtins
import logging
import os
import re
import tempfile

import pytest

from ivy_lsp.core.analysis.lexer_requirement_extractor import extract_requirements_lexer
from ivy_lsp.core.analysis.requirement_graph import RequirementGraph
from ivy_lsp.core.semantic.nodes import RfcAnnotation, RfcRequirement
from ivy_lsp.core.semantic.rfc_annotations import (
    compute_coverage,
    exact_manifest_id,
    find_manifests,
    load_manifest_with_metadata,
    load_manifests,
    load_requirement_manifest,
    normalize_tag_to_manifest_ids,
    parse_file_rfc_annotations,
    parse_rfc_tags,
)
from ivy_lsp.infra.utils.protocol_names import infer_protocol_from_path
from ivy_lsp.mcp.tools._helpers import resolve_effective_protocol
from tests.helpers.access_denied import deny_listing
from tests.helpers.diagnostics_tool import standalone_context
from tests.helpers.unreadable_yaml import UNREADABLE_VALUES, kind_said


class TestParseRfcTags:
    def test_a_bare_number_is_a_local_requirement_label(self):
        assert parse_rfc_tags("    require x > 0; # [4]") == []

    def test_single_rfc_tag(self):
        assert parse_rfc_tags("    require x > 0; # [rfc9000:4.1]") == ["rfc9000:4.1"]

    def test_multi_tag(self):
        result = parse_rfc_tags("    require x > 0; # [rfc9000:4.1, rfc9000:8.1]")
        assert result == ["rfc9000:4.1", "rfc9000:8.1"]

    def test_no_tag(self):
        assert parse_rfc_tags("    require x > 0;") == []

    def test_empty_line(self):
        assert parse_rfc_tags("") == []

    def test_tag_with_trailing_whitespace(self):
        assert parse_rfc_tags("    require x > 0; # [rfc9000:7]   ") == ["rfc9000:7"]

    def test_a_label_with_no_document_id_is_not_an_rfc_tag(self):
        assert parse_rfc_tags("    require x > 0; # [frame:ack.sent]") == []

    def test_invalid_tag_ignored(self):
        # Tags with special chars fail the outer bracket regex entirely
        # since @ is not in [\w:.,\s]
        result = parse_rfc_tags("    require x > 0; # [valid, inv@lid]")
        assert result == []  # outer regex rejects entire bracket group

    def test_mixed_valid_and_empty_tags(self):
        # Empty entries from extra commas are filtered out
        result = parse_rfc_tags("    require x > 0; # [rfc9000:4.1, , rfc9000:8.1]")
        assert result == ["rfc9000:4.1", "rfc9000:8.1"]

    def test_three_tags(self):
        result = parse_rfc_tags("    require x; # [rfc9000:1, rfc9000:2, rfc9000:3]")
        assert result == ["rfc9000:1", "rfc9000:2", "rfc9000:3"]

    # -- C2: commented-out code filtering --

    def test_commented_out_code_skipped(self):
        """C2: Tags on commented-out code lines must not be extracted."""
        assert parse_rfc_tags("#require foo # [rfc9000:11]") == []

    def test_commented_out_code_with_leading_space(self):
        assert parse_rfc_tags("    #require foo # [rfc9000:8]") == []

    def test_pure_tag_comment_parsed(self):
        """C2: A standalone tag comment like '# [rfc9000:8]' is parsed."""
        assert parse_rfc_tags("# [rfc9000:8]") == ["rfc9000:8"]

    def test_a_standalone_bare_number_comment_is_dropped(self):
        assert parse_rfc_tags("# [8]") == []

    def test_pure_tag_comment_with_leading_space(self):
        assert parse_rfc_tags("    # [rfc9000:4.1]") == ["rfc9000:4.1"]

    def test_pure_tag_comment_multi(self):
        assert parse_rfc_tags("  # [rfc9000:4.1, rfc9000:8.1]") == [
            "rfc9000:4.1",
            "rfc9000:8.1",
        ]

    def test_a_bare_number_on_a_struct_field_is_dropped(self):
        """A bare number on a struct field is not an RFC tag."""
        assert parse_rfc_tags("payload : frame.arr # [8]") == []

    def test_a_local_requirement_label_on_live_code_is_dropped(self):
        assert parse_rfc_tags("require x; # [8]") == []

    def test_a_repeated_rfc_tag_is_kept_once(self):
        line = "# [rfc9000:4.1] restated as [rfc9000:4.1]"
        assert parse_rfc_tags(line) == ["rfc9000:4.1"]

    # -- Descriptive comment annotations --

    def test_descriptive_comment_with_qualified_tag(self):
        """Descriptive comments like '# Description [rfc4271:8]' are parsed."""
        assert parse_rfc_tags("# BGP Connection FSM [rfc4271:8]") == ["rfc4271:8"]

    def test_descriptive_comment_with_subsection_tag(self):
        assert parse_rfc_tags("# Per-speaker state [rfc4271:8.2.1]") == [
            "rfc4271:8.2.1"
        ]

    def test_descriptive_comment_with_multi_tags(self):
        result = parse_rfc_tags("# Error handling [rfc4271:6.1, rfc4271:6.2]")
        assert result == ["rfc4271:6.1", "rfc4271:6.2"]

    def test_a_local_requirement_label_after_a_description_is_dropped(self):
        assert parse_rfc_tags("# Some description [8]") == []

    def test_a_bracket_in_code_with_no_hash_is_never_read(self):
        """A code line with no '#' has no comment, so its bracket is no RFC tag."""
        assert parse_rfc_tags("x := a[rfc9000:1];") == []

    def test_a_bracket_in_code_before_the_hash_is_never_read(self):
        """Only the text from the first '#' is read for an RFC tag."""
        line = "require f[rfc9000:1] = 0; # [rfc9000:4.1]"
        assert parse_rfc_tags(line) == ["rfc9000:4.1"]

    def test_markdown_heading_with_tag_rejected(self):
        """## headings have a second '#' which triggers the commented-out code guard."""
        assert parse_rfc_tags("## Section [rfc4271:8]") == []


class TestRfcTagShape:
    """A label is an RFC tag only when it names a document and a section.

    The document id is lowercase letters then digits, and the section is an
    RFC section's number: a numbered section (a digit first) or an appendix
    id as the RFC parser makes it (one capital letter, then ``.number``
    groups), which named parts may follow. Every other label is not an RFC
    tag (local requirement labels among them), read from the text alone and
    kept by neither store.
    """

    @pytest.mark.parametrize(
        "line",
        [
            "# [4]",
            "require x; # [8]",
            "# [4.1]",
            "require pkt.src_cid = pkt.src_cid_i; #[B:2]",
            "require ~x(src);  #[1c]",
            "require x > 0; # [frame:ack.sent]",
            "require x > 0; # [RFC9000:4.1]",
            "require x > 0; # [rfc9000:a1]",
            "# [rfc4271:hold_timer]",
        ],
    )
    def test_a_local_requirement_label_gives_no_tag(self, line):
        assert parse_rfc_tags(line) == []

    @pytest.mark.parametrize(
        "label",
        ["rfc٩:4", "rfc9000:٤"],
        ids=["document-id", "section"],
    )
    def test_a_non_ascii_digit_is_not_an_rfc_tag(self, label):
        """An Arabic-Indic digit is a digit to Unicode, never to an RFC tag."""
        assert parse_rfc_tags(f"require x > 0; # [{label}]") == []

    @pytest.mark.parametrize(
        "line",
        [
            "require x > 0; # [minip1:2.1]",
            "# A ping is answered [minip1:2.1]",
            "# [minip1:2.1] a peer MUST answer every ping",
        ],
    )
    def test_a_document_id_of_letters_then_digits_is_kept_anywhere(self, line):
        assert parse_rfc_tags(line) == ["minip1:2.1"]

    @pytest.mark.parametrize(
        "tag", ["rfc4271:4.2:hold_timer_calc", "rfc4271:5.1.2:b:1"]
    )
    def test_a_section_may_carry_named_parts(self, tag):
        assert parse_rfc_tags(f"require x > 0; # [{tag}]") == [tag]

    @pytest.mark.parametrize(
        "tag", ["rfc9002:A", "rfc9002:A.1", "rfc9002:A.1.1", "rfc4271:E:tcp_md5"]
    )
    def test_an_appendix_section_is_kept(self, tag):
        """An appendix id as the RFC parser makes it, named parts and all."""
        assert parse_rfc_tags(f"require x > 0; # [{tag}]") == [tag]

    @pytest.mark.parametrize(
        "label", ["rfc9002:A1", "rfc9000:TODO", "rfc9000:Note.x", "rfc9002:a.1"]
    )
    def test_an_appendix_look_alike_gives_no_tag(self, label):
        """The RFC parser makes none: letter and digits joined, a word, lower case."""
        assert parse_rfc_tags(f"require x > 0; # [{label}]") == []

    def test_each_label_of_a_bracket_is_judged_alone(self):
        assert parse_rfc_tags("require x; # [8, rfc9000:4.1]") == ["rfc9000:4.1"]

    def test_a_mixed_bracket_before_prose_keeps_its_rfc_tag(self):
        line = "# [8, rfc9000:4.1] an endpoint MUST NOT send data"
        assert parse_rfc_tags(line) == ["rfc9000:4.1"]


def _appendix_requirement(req_id: str) -> RfcRequirement:
    return RfcRequirement(
        id=req_id,
        rfc="RFC9002",
        section=req_id.split(":", 1)[1],
        text="...",
        level="MUST",
    )


class TestAnAppendixTagReachesCoverage:
    """An appendix tag in source text is credited as a numbered one is."""

    def test_an_exact_appendix_tag_credits_and_a_coarse_one_warns(self):
        source = (
            "before foo.step {\n"
            "    require x > 0; # [rfc9002:A.1]\n"
            "    require y > 0; # [rfc9002:A]\n"
            "}\n"
        )
        anns = parse_file_rfc_annotations(source, "probe.ivy")
        reqs = {
            r: _appendix_requirement(r)
            for r in ("rfc9002:A.1", "rfc9002:A.10", "rfc9002:A1x", "rfc9002:B.1")
        }

        stats = compute_coverage(anns, reqs)

        assert (stats.total, stats.covered) == (4, 1)
        assert stats.warnings == [
            "Coarse tag [rfc9002:A] (1 site) is not an exact requirement ID; it "
            "only resolves via prefix expansion to 2 requirement(s), none "
            "credited by this tag. Credited by no tag in this reading: "
            "['rfc9002:A.10']; credited by an exact tag elsewhere in this "
            "reading: ['rfc9002:A.1']. Use an exact tag per requirement."
        ]
        assert stats.reached_only_via_prefix == 1

    def test_an_appendix_tag_covers_its_requirement_through_the_graph(self):
        source = "before foo.step {\n    require x > 0; # [rfc9002:A.1]\n}\n"
        reqs, writes = extract_requirements_lexer(source, "probe.ivy")
        graph = RequirementGraph()
        graph.add_rfc_requirement(_appendix_requirement("rfc9002:A.1"))

        graph.add_file_requirements("probe.ivy", reqs, writes)

        assert graph.get_coverage_stats() == {
            "total": 1,
            "covered": 1,
            "uncovered": 0,
        }


class TestRfcShapedTagAnywhereOnLine:
    r"""RFC tags are recognized anywhere on the line, not just at EOL.

    Both regressions were found live in the real BGP corpus: the old
    end-anchored patterns matched only a bracket followed by ``\s*$``, so a
    tag followed by any prose -- a citation, a trailing clause, even a
    single trailing colon -- was silently invisible to every coverage
    number this project publishes. Every case below is copied verbatim
    (or trivially minimized) from real annotations in
    ``protocol-testing/bgp/bgp_stack/bgp_fsm.ivy``,
    ``bgp_utils/bgp_time.ivy``, ``bgp_stack/bgp_path_attribute.ivy``,
    ``bgp_tests/speaker_tests/*.ivy``, and ``bgp_utils/bgp_ser_update.ivy``.

    Only an RFC tag is ever kept: a bare word or number (``[chris]``,
    ``[8]``) is never one, so a stray bracketed note cannot become a
    phantom annotation -- see ``TestRfcShapedTagSafety`` below for the
    adversarial cases this is guarding against.
    """

    # -- Cause 1: tag followed by prose, comment lines --

    def test_comment_line_tag_then_quoted_prose(self):
        """bgp_speaker_behavior.ivy:54 -- tag then an RFC quotation."""
        line = (
            '# [rfc4271:1.1] "A given BGP speaker sets the value of its '
            "BGP Identifier to"
        )
        assert parse_rfc_tags(line) == ["rfc4271:1.1"]

    def test_comment_line_prefix_then_tag_then_colon_quote(self):
        """bgp_update_message.ivy:115 -- 'Per [tag]: "..."' pattern."""
        line = '# Per [rfc4271:4.3]: "An UPDATE message might advertise only routes'
        assert parse_rfc_tags(line) == ["rfc4271:4.3"]

    def test_comment_line_tag_then_trailing_clause(self):
        """bgp_fsm.ivy:17 -- tag then a long explanatory clause."""
        line = (
            "# [rfc4271:8.2.2] Idle's start events (1, 3) move the FSM to "
            "Connect, and the"
        )
        assert parse_rfc_tags(line) == ["rfc4271:8.2.2"]

    def test_comment_line_tag_then_trailing_colon(self):
        """bgp_path_attribute.ivy:541 -- tag immediately followed by ':'."""
        line = "    # Wire-size per [rfc4271:4.3] & [rfc4271:5.1.2]:"
        assert parse_rfc_tags(line) == ["rfc4271:4.3", "rfc4271:5.1.2"]

    # -- Cause 1: tag followed by prose, code lines with inline comments --

    def test_code_line_inline_comment_tag_then_trailing_note(self):
        """bgp_fsm.ivy:234 -- inline comment, tag then a '-- note'."""
        line = (
            "        require true; # [rfc4271:8.2.2:holdtimer] "
            "-- state check via bgp_time.ivy:61"
        )
        assert parse_rfc_tags(line) == ["rfc4271:8.2.2:holdtimer"]

    def test_code_line_inline_comment_tag_then_word(self):
        """bgp_time.ivy:27 -- inline comment, tag then a trailing word."""
        line = "connect_retry_time(C) := 120;    # [rfc4271:10] suggested default"
        assert parse_rfc_tags(line) == ["rfc4271:10"]

    def test_code_line_inline_comment_descriptive_prefix_before_tag(self):
        """bgp_path_attribute.ivy:487 -- words between '#' and '[', tag at EOL.

        The old code-line pattern required '#' to be followed only by
        whitespace before '[', so this was invisible even though the tag
        itself sits at the true end of line.
        """
        line = "        require f.optional;    # optional attribute [rfc4271:5.1.7]"
        assert parse_rfc_tags(line) == ["rfc4271:5.1.7"]

    # -- Cause 2: '//' embedded-C++ comment syntax --

    def test_cpp_comment_line_tag_then_prose(self):
        """bgp_ser_update.ivy:71 -- '//' comment, tag then prose."""
        line = "        // inside an AS_PATH attribute. [rfc4271:4.3]"
        assert parse_rfc_tags(line) == ["rfc4271:4.3"]

    def test_cpp_comment_line_tag_then_prose_2(self):
        """bgp_ser_update.ivy:307."""
        line = "                // fixed length we know up front. [rfc4271:4.3]"
        assert parse_rfc_tags(line) == ["rfc4271:4.3"]

    def test_cpp_comment_line_tag_then_prose_3(self):
        """bgp_ser_update.ivy:485."""
        line = (
            "            // which landed in res between (offset+1) and "
            "res.size(). [rfc4271:4.3]"
        )
        assert parse_rfc_tags(line) == ["rfc4271:4.3"]

    def test_cpp_comment_line_two_bracket_groups_both_recovered(self):
        """bgp_ser_update.ivy:343 -- two SEPARATE bracket groups on one line.

        A single ``.search()`` only ever finds the first satisfying
        match, so both the old end-anchored regex (had it applied to
        '//' at all) and a naive single-match unanchored regex would
        silently drop ``rfc4271:5:transitive``. Both tags must survive,
        in left-to-right document order.
        """
        line = (
            "                // RFC 4271 Section 5 flag bytes per attribute "
            "class [rfc4271:5:transitive] [rfc4271:5:partial]"
        )
        assert parse_rfc_tags(line) == ["rfc4271:5:transitive", "rfc4271:5:partial"]

    def test_cpp_commented_out_code_is_dropped(self):
        """A second '//' before the bracket marks commented-out code, as '#' does."""
        assert parse_rfc_tags("// note [rfc4271:4.3]") == ["rfc4271:4.3"]
        assert parse_rfc_tags("// a // [rfc4271:4.3]") == []

    # -- Multi-bracket lines found on '#' comment lines (silent first-tag drop) --

    def test_hash_comment_two_bracket_groups_both_recovered(self):
        """bgp_speaker_test_fsm_events.ivy:3.

        Before this fix, the old comment-line pattern (single ``.search()``,
        end anchored) already matched this line -- but only captured the
        LAST bracket, silently dropping ``rfc4271:8.1``. The line counted
        as "parsed" in the old 170-annotation total, but the requirement
        was never actually credited.
        """
        line = "# BGP FSM Event Compliance Test [rfc4271:8.1] [rfc4271:8.2.2]"
        assert parse_rfc_tags(line) == ["rfc4271:8.1", "rfc4271:8.2.2"]

    def test_hash_comment_two_bracket_groups_both_recovered_2(self):
        """bgp_path_attribute.ivy:311 -- same silent-drop shape."""
        line = (
            "# Track received AS_PATH for iBGP/eBGP mutation checking "
            "[rfc4271:5.1.2:internal] [rfc4271:5.1.2:external]"
        )
        assert parse_rfc_tags(line) == [
            "rfc4271:5.1.2:internal",
            "rfc4271:5.1.2:external",
        ]

    # -- Regression guard: commented-out code stays excluded --

    def test_commented_out_code_with_prose_tag_still_rejected(self):
        """bgp_path_attribute.ivy:515-518 -- illustrative commented-out code.

        These lines carry a genuine ``rfc4271:...`` RFC tag, but are
        themselves inside a ``#``-commented-out block (a second '#'
        precedes the bracket). The commented-out-code guard applies per
        bracket -- not just once for the whole line.
        """
        lines = [
            "#   - require as_values.end > 0   # [rfc4271:5.1.2] "
            "non-empty AS_SEQUENCE segment",
            "#   - require transitive          # [rfc4271:5] "
            "well-known MUST be transitive",
            "#   - require ~optional           # [rfc4271:5] well-known = not optional",
            "#   - require ~partial            # [rfc4271:5] "
            "MUST NOT be partial for well-known",
        ]
        for line in lines:
            assert parse_rfc_tags(line) == [], line

    def test_markdown_heading_with_prose_tag_still_rejected(self):
        """A '##' heading with a non-EOL tag is still commented-out-code shaped."""
        assert parse_rfc_tags("## Section [rfc4271:8] more text") == []


class TestRfcShapedTagSafety:
    """Adversarial '//' cases the RFC tag shape must reject.

    Embedded C++ comments routinely end in an unrelated bracketed remark (an
    array index, a TODO note). None of these names a document and a section,
    so none is an RFC tag and none becomes a phantom annotation.
    """

    def test_cpp_comment_trailing_bracket_not_rfc_shaped_rejected(self):
        """A '//' comment ending in a non-tag bracket must not be parsed."""
        assert parse_rfc_tags("// patch res[offset]") == []

    def test_cpp_comment_bare_numeric_not_rfc_shaped_rejected(self):
        assert parse_rfc_tags("// see the buffer at index [3]") == []

    def test_cpp_comment_bare_word_not_rfc_shaped_rejected(self):
        assert parse_rfc_tags("// still not implemented [chris]") == []


class TestLocalLabelBesideAnRfcTag:
    """A local requirement label sharing a line with an RFC tag is still dropped.

    ``# desc [rfc4271:5] more [8]`` holds two independent brackets. Each label
    is judged alone, so the RFC tag is kept and ``8`` is not: it never reaches
    ``normalize_tag_to_manifest_ids`` or any coverage count.
    """

    def test_bare_numeric_in_separate_bracket_does_not_ride_along(self):
        line = "# desc [rfc4271:5] more [8]"
        tags = parse_rfc_tags(line)
        assert tags == ["rfc4271:5"]
        assert "8" not in tags

        # End-to-end: the annotation that actually reaches compute_coverage
        # carries only the real tag, so "8" cannot prefix-expand downstream.
        # Written tag-first so the line is an annotation at all -- the same
        # tags trailing a description are a citation and reach nothing -- and
        # with code beneath it, since a tag-leading comment that annotates no
        # code is a section header and credits nothing (ticket 24).
        anns = parse_file_rfc_annotations(
            "# [rfc4271:5] desc more [8]\nrequire x > 0;\n", "test.ivy"
        )
        assert len(anns) == 1
        assert anns[0].tags == ["rfc4271:5"]

    def test_bare_numeric_in_separate_bracket_code_line_does_not_ride_along(self):
        """Same shape, code-line branch (inline '#' comment, not a comment line).

        The code-line branch has no "second comment marker" guard at all
        (unlike the comment-line branch), so the bracket after the second
        '#' is read, and only the shape of its label drops it.
        """
        line = "require x; # foo [rfc4271:5] # [8]"
        tags = parse_rfc_tags(line)
        assert tags == ["rfc4271:5"]
        assert "8" not in tags

    def test_single_bracket_comma_list_keeps_only_its_rfc_tag(self):
        """One bracket's labels are judged alone, as two brackets' are."""
        assert parse_rfc_tags("require x; # [8, rfc9000:4.1]") == ["rfc9000:4.1"]


class TestHashScopeIsNotALexer:
    """The code-line branch's '#'-scoping comment overclaimed protection.

    ``line_text.find("#")`` is a plain character search, not a lexer --
    it cannot distinguish a genuine Ivy/C++ comment marker from a '#'
    character that happens to appear inside a string literal earlier on
    the same line. This test pins the ACTUAL current behavior (the tag
    IS extracted from inside the string) so the corrected comment
    cannot silently drift back to overclaiming a protection that was
    never implemented. No corpus instance of this shape exists today; a
    real fix needs genuine tokenization and is deliberately deferred
    (see the fix report) rather than bolted on here.
    """

    def test_hash_inside_string_literal_is_still_scanned(self):
        line = 'x := "# [rfc4271:5]";'
        assert parse_rfc_tags(line) == ["rfc4271:5"]


class TestParseFileRfcAnnotations:
    def test_single_annotation(self):
        source = "require x > 0; # [rfc9000:4.1]\nrequire y > 0;"
        anns = parse_file_rfc_annotations(source, "test.ivy")
        assert len(anns) == 1
        assert anns[0].file == "test.ivy"
        assert anns[0].line == 0
        assert anns[0].tags == ["rfc9000:4.1"]

    def test_multi_annotations(self):
        source = "require x; # [rfc9000:1]\ncode\nrequire y; # [rfc9000:2, rfc9000:3]"
        anns = parse_file_rfc_annotations(source, "test.ivy")
        assert len(anns) == 2
        assert anns[0].tags == ["rfc9000:1"]
        assert anns[1].tags == ["rfc9000:2", "rfc9000:3"]

    def test_local_requirement_labels_make_no_annotation(self):
        """Local requirement labels make no annotation.

        ``#[B:2]`` and ``#[1c]`` each cite an item of a requirement list written
        in a comment of the model.
        """
        source = (
            "require pkt.src_cid = pkt.src_cid_i; #[B:2]\n" "require ~x(src);  #[1c]\n"
        )
        assert parse_file_rfc_annotations(source, "quic_packet.ivy") == []

    def test_annotation_shapes_that_attach_to_code(self):
        """A tag counts when it opens its comment or sits on a code line.

        A tag reached part-way through a descriptive sentence is a citation:
        crediting those meant documenting a requirement covered it. See
        tests/test_rfc_annotation_attachment.py for the full rule.
        """
        source = (
            "# BGP Connection FSM [rfc4271:8]\n"
            "# [rfc4271:8.2.1] per-speaker state\n"
            "action connect = {\n"
            "    require connected # [rfc4271:4.2]\n"
            "}\n"
        )
        anns = parse_file_rfc_annotations(source, "bgp.ivy")
        assert [a.tags for a in anns] == [["rfc4271:8.2.1"], ["rfc4271:4.2"]]
        # Line 0's tag trails a description, so it annotates nothing.
        assert all(a.line != 0 for a in anns)

    def test_no_annotations(self):
        source = "require x > 0;\nrequire y > 0;"
        anns = parse_file_rfc_annotations(source, "test.ivy")
        assert len(anns) == 0


class TestInferProtocolFromPath:
    def test_protocol_testing_prefix(self):
        assert (
            infer_protocol_from_path("protocol-testing/bgp/bgp_stack/foo.ivy") == "bgp"
        )

    def test_protocol_testing_quic(self):
        assert (
            infer_protocol_from_path("protocol-testing/quic/quic_stack/bar.ivy")
            == "quic"
        )

    def test_relative_known_protocol(self):
        assert infer_protocol_from_path("bgp/bgp_tests/speaker_tests/test.ivy") == "bgp"

    def test_unknown_first_component_returns_none(self):
        assert infer_protocol_from_path("tests/unit/foo.ivy") is None

    def test_empty_path_returns_none(self):
        assert infer_protocol_from_path("") is None

    def test_dot_prefixed_returns_none(self):
        assert infer_protocol_from_path(".hidden/something") is None


@pytest.mark.parametrize(
    ("name", "protocol"),
    [
        ("protocol-testing/mqtt/mqtt_tests/t.ivy", "mqtt"),
        ("mqtt/mqtt_tests/t.ivy", "mqtt"),
        ("./mqtt/mqtt_tests/t.ivy", "mqtt"),
        ("specs/coap_src/coap_tests/t.ivy", "coap"),
        ("coap/coap_tests/t.ivy", "coap"),
        ("mqtt", "mqtt"),
        ("./mqtt/", "mqtt"),
        ("protocol-testing/mqtt", "mqtt"),
        ("coap", "coap"),
        ("mqtt/of_coap.ivy", "mqtt"),
        ("protocol-testing/loose.ivy", None),
        ("protocol-testing", None),
        ("loose.ivy", None),
        ("tools/t.ivy", None),
    ],
)
def test_a_test_gives_its_protocol_however_it_is_named(tmp_path, name, protocol):
    """The protocol is the folder that holds the file, by a link's name for a link."""
    protocols = tmp_path / "protocol-testing"
    for folder in (
        protocols / "mqtt" / "mqtt_tests",
        tmp_path / "specs" / "coap_src" / "coap_tests",
        tmp_path / "tools",
    ):
        folder.mkdir(parents=True)
        (folder / "t.ivy").write_text("#lang ivy1.7\n")
    (protocols / "loose.ivy").write_text("#lang ivy1.7\n")
    (protocols / "coap").symlink_to(tmp_path / "specs" / "coap_src")
    (protocols / "mqtt" / "of_coap.ivy").symlink_to(
        tmp_path / "specs" / "coap_src" / "coap_tests" / "t.ivy"
    )
    _state, ctx = standalone_context(tmp_path)

    assert resolve_effective_protocol(ctx, None, name) == protocol
    assert resolve_effective_protocol(ctx, "bgp", name) == "bgp"


class TestLoadRequirementManifest:
    def test_load_valid_manifest(self):
        content = """\
rfc: "RFC9000"
requirements:
  rfc9000:4.1:
    text: "senders MUST NOT send data"
    section: "4.1"
    level: MUST
    layer: frame
    testable: true
  rfc9000:8.1:
    text: "SHOULD validate tokens"
    section: "8.1"
    level: SHOULD
    layer: connection
    testable: true
"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write(content)
            path = f.name
        try:
            reqs = load_requirement_manifest(path)
            assert len(reqs) == 2
            assert "rfc9000:4.1" in reqs
            assert reqs["rfc9000:4.1"].level == "MUST"
            assert reqs["rfc9000:4.1"].rfc == "RFC9000"
            assert reqs["rfc9000:8.1"].level == "SHOULD"
        finally:
            os.unlink(path)

    def test_a_sentence_with_no_keyword_loads_as_level_none(self):
        """``NONE`` is a sixth level: the sentence carries no BCP 14 keyword."""
        content = """\
rfc: "RFC4271"
requirements:
  rfc4271:4.2:
    text: "The first message sent by each side is an OPEN message."
    section: "4.2"
    level: NONE
    layer: message
    testable: true
"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write(content)
            path = f.name
        try:
            result = load_manifest_with_metadata(path)
        finally:
            os.unlink(path)
        assert result.warnings == []
        assert result.requirements["rfc4271:4.2"].level == "NONE"
        anns = [RfcAnnotation(id="a:0:0", file="a.ivy", line=0, tags=["rfc4271:4.2"])]
        stats = compute_coverage(anns, result.requirements)
        assert stats.by_level == {"NONE": {"total": 1, "covered": 1}}

    def test_by_level_reads_one_bucket_for_a_keyword_and_its_spellings(self, tmp_path):
        """Coverage counts ``SHALL``, ``must`` and ``MUST`` in one ``MUST`` bucket.

        The loader stores a level as its canonical BCP 14 keyword.
        """
        path = tmp_path / "x_requirements.yaml"
        path.write_text(
            'rfc: "RFC9000"\n'
            "requirements:\n"
            "  rfc9000:1:\n    text: t\n    section: '1'\n    level: SHALL\n"
            "  rfc9000:2:\n    text: t\n    section: '2'\n    level: must\n"
            "  rfc9000:3:\n    text: t\n    section: '3'\n    level: MUST\n",
            encoding="utf-8",
        )
        reqs = load_requirement_manifest(str(path))
        anns = [RfcAnnotation(id="a:0:0", file="a.ivy", line=0, tags=["rfc9000:1"])]
        stats = compute_coverage(anns, reqs)
        assert stats.by_level == {"MUST": {"total": 3, "covered": 1}}

    def test_load_nonexistent_returns_empty(self):
        reqs = load_requirement_manifest("/nonexistent/path.yaml")
        assert reqs == {}

    @UNREADABLE_VALUES
    def test_a_manifest_yaml_cannot_build_loads_as_none(self, tmp_path, caplog, value):
        path = tmp_path / "x_requirements.yaml"
        path.write_bytes(b"rfc: RFC9000\nrequirements: " + value)
        assert load_requirement_manifest(str(path)) == {}
        assert f"Failed to load manifest {path}" in caplog.text
        loaded = load_manifest_with_metadata(str(path))
        assert loaded.requirements == {}
        [warning] = loaded.warnings
        assert warning.startswith(f"Failed to load: {kind_said(value)}")


_LISTS_ONE = (
    "rfc: X\nrequirements:\n  x:1:\n    text: t\n    section: '1'\n    level: MUST\n"
)
_ROOT = "Manifest root is not a mapping"
_REQUIREMENTS = "'requirements' field is not a mapping"


@pytest.fixture
def opened(monkeypatch) -> list[str]:
    """Every manifest that is opened from here on, in order."""
    met: list[str] = []
    real = builtins.open

    def noted(file, *args, **kwargs):
        if str(file).endswith("_requirements.yaml"):
            met.append(str(file))
        return real(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", noted)
    return met


class TestAManifestIsReadOnce:
    """What a load says of a manifest is said of the text its requirements are from."""

    @pytest.fixture
    def path(self, tmp_path):
        return tmp_path / "x_requirements.yaml"

    def test_the_requirements_and_the_rest_come_from_one_read(self, path, opened):
        path.write_text(_LISTS_ONE + "metadata:\n  source: s\n")

        loaded = load_manifest_with_metadata(str(path))

        assert opened == [str(path)]
        assert list(loaded.requirements) == ["x:1"]
        assert loaded.metadata is not None and loaded.metadata.source == "s"
        assert (loaded.warnings, loaded.cause, loaded.unread) == ([], None, False)

    def test_a_failure_keeps_its_cause(self, path):
        loaded = load_manifest_with_metadata(str(path))

        assert loaded.unread
        assert isinstance(loaded.cause, FileNotFoundError)
        assert loaded.warnings == [f"Failed to load: {loaded.cause}"]

    @pytest.mark.parametrize(
        ("text", "said"),
        [
            ("", _ROOT),
            ("- a\n- b\n", _ROOT),
            ("rfc: X\nrequirements: [a, b]\n", _REQUIREMENTS),
            ("rfc: X\nrequirements: soon\n", _REQUIREMENTS),
        ],
        ids=["empty", "list", "requirements a list", "requirements a text"],
    )
    def test_one_of_another_shape_is_not_read(self, path, text, said):
        path.write_text(text)

        loaded = load_manifest_with_metadata(str(path))

        assert loaded.unread
        assert str(loaded.cause) == said
        assert loaded.warnings == [said]
        assert loaded.requirements == {}

    @pytest.mark.parametrize("held", ["", "requirements:\n", "requirements: {}\n"])
    def test_one_that_lists_none_is_read(self, path, held):
        path.write_text("rfc: X\n" + held)

        loaded = load_manifest_with_metadata(str(path))

        assert (loaded.unread, loaded.cause, loaded.requirements) == (False, None, {})

    def test_an_entry_that_is_no_mapping_is_left_out_alone(self, path):
        path.write_text(_LISTS_ONE + "  x:2: only a text\n  3:\n")

        loaded = load_manifest_with_metadata(str(path))

        assert not loaded.unread
        assert list(loaded.requirements) == ["x:1"]
        assert loaded.left_out == ["x:2", "3"]

    def test_the_log_names_what_a_load_met(self, path, caplog):
        path.write_text("requirements: [")
        with caplog.at_level(logging.WARNING):
            assert load_requirement_manifest(str(path)) == {}
        assert f"Failed to load manifest {path}" in caplog.text

        caplog.clear()
        path.write_text(_LISTS_ONE.replace("rfc: X\n", ""))
        with caplog.at_level(logging.WARNING):
            assert list(load_requirement_manifest(str(path))) == ["x:1"]
        assert f"Manifest {path}: Missing or empty 'rfc' field" in caplog.text


class TestLoadManifests:
    @pytest.fixture
    def folder(self, tmp_path):
        """Protocol p with a broken manifest and one that lists a requirement."""
        folder = tmp_path / "protocol-testing/p"
        folder.mkdir(parents=True)
        (folder / "a_requirements.yaml").write_text("requirements: [")
        (folder / "b_requirements.yaml").write_text(_LISTS_ONE)
        other = tmp_path / "protocol-testing/q"
        other.mkdir()
        (other / "c_requirements.yaml").write_text(_LISTS_ONE.replace("x:1", "y:1"))
        return folder

    def test_each_manifest_comes_with_what_its_load_met(self, tmp_path, folder, opened):
        found = load_manifests(str(tmp_path), "p", exclude_paths=())

        assert [
            (os.path.basename(m.path), m.unread, list(m.requirements)) for m in found
        ] == [
            ("a_requirements.yaml", True, []),
            ("b_requirements.yaml", False, ["x:1"]),
        ]
        assert opened == [m.path for m in found]

    def test_with_no_protocol_it_loads_every_protocols(self, tmp_path, folder):
        found = load_manifests(str(tmp_path), exclude_paths=())

        assert [rid for m in found for rid in m.requirements] == ["x:1", "y:1"]

    def test_an_excluded_folder_is_left_out(self, tmp_path, folder):
        found = load_manifests(
            str(tmp_path), exclude_paths=("protocol-testing/p",), unread=[]
        )

        assert [rid for m in found for rid in m.requirements] == ["y:1"]

    def test_a_folder_that_cannot_be_listed_is_given_back(
        self, tmp_path, folder, monkeypatch
    ):
        deny_listing(monkeypatch, folder)
        unread: list[OSError] = []

        found = load_manifests(str(tmp_path), exclude_paths=(), unread=unread)

        assert [os.path.basename(m.path) for m in found] == ["c_requirements.yaml"]
        assert [exc.filename for exc in unread] == [str(folder)]


class TestFindManifests:
    def test_finds_manifests_in_protocol_testing(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            pt = os.path.join(tmpdir, "protocol-testing", "quic")
            os.makedirs(pt)
            manifest = os.path.join(pt, "quic_requirements.yaml")
            with open(manifest, "w") as f:
                f.write("rfc: test\n")
            results = find_manifests(tmpdir, exclude_paths=())
            assert len(results) == 1
            assert results[0] == manifest

    def test_no_protocol_testing_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            assert find_manifests(tmpdir, exclude_paths=()) == []

    def test_finds_manifests_in_protocol_dir_directly(self):
        """IndexBuilder passes protocol_dir (e.g. protocol-testing/quic).

        Which has no protocol-testing/ child.  find_manifests should fall
        back to searching the root itself.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest = os.path.join(tmpdir, "rfc9000_requirements.yaml")
            with open(manifest, "w") as f:
                f.write("rfc: RFC9000\nrequirements: {}\n")
            results = find_manifests(tmpdir, exclude_paths=())
            assert len(results) == 1
            assert results[0] == manifest


class TestComputeCoverage:
    def test_full_coverage(self):
        reqs = {
            "rfc9000:4.1": RfcRequirement(
                id="rfc9000:4.1",
                rfc="RFC9000",
                section="4.1",
                text="must",
                level="MUST",
                layer="frame",
            ),
        }
        anns = [RfcAnnotation(id="a:0:0", file="a.ivy", line=0, tags=["rfc9000:4.1"])]
        stats = compute_coverage(anns, reqs)
        assert stats.total == 1
        assert stats.covered == 1
        assert stats.uncovered == 0

    def test_partial_coverage(self):
        reqs = {
            "a": RfcRequirement(id="a", rfc="X", section="1", text="t", level="MUST"),
            "b": RfcRequirement(id="b", rfc="X", section="2", text="t", level="SHOULD"),
        }
        anns = [RfcAnnotation(id="x:0:0", file="x.ivy", line=0, tags=["a"])]
        stats = compute_coverage(anns, reqs)
        assert stats.total == 2
        assert stats.covered == 1
        assert stats.uncovered == 1
        assert stats.by_level["MUST"]["covered"] == 1
        assert stats.by_level["SHOULD"]["covered"] == 0

    def test_empty_coverage(self):
        stats = compute_coverage([], {})
        assert stats.total == 0
        assert stats.covered == 0

    def test_a_local_label_built_by_hand_credits_nothing_and_is_unresolvable(self):
        """A hand-built annotation tagged ``4`` names no requirement at all.

        The parser never stores such a label; built by hand, it is matched
        as written, so it is neither an exact id nor a prefix of one.
        """
        reqs = {
            "rfc9000:4.1": RfcRequirement(
                id="rfc9000:4.1",
                rfc="RFC9000",
                section="4.1",
                text="test",
                level="MUST",
                layer="frame",
            ),
        }
        anns = [RfcAnnotation(id="t:10:0", file="t.ivy", line=10, tags=["4"])]
        stats = compute_coverage(anns, reqs)
        assert stats.covered == 0
        assert stats.total == 1
        assert len(stats.warnings) == 1
        assert stats.warnings[0].startswith("Unresolvable tag [4]")

    def test_a_dotted_local_label_credits_nothing(self):
        """A hand-built ``4.1`` is not qualified into rfc9000:4.1."""
        reqs = {
            "rfc9000:4.1": RfcRequirement(
                id="rfc9000:4.1",
                rfc="RFC9000",
                section="4.1",
                text="test",
                level="MUST",
                layer="",
            ),
            "rfc9000:4.6": RfcRequirement(
                id="rfc9000:4.6",
                rfc="RFC9000",
                section="4.6",
                text="test2",
                level="SHOULD",
                layer="",
            ),
        }
        anns = [RfcAnnotation(id="t:5:0", file="t.ivy", line=5, tags=["4.1"])]
        stats = compute_coverage(anns, reqs)
        assert stats.covered == 0


class TestNormalizeTagToManifestIds:
    def test_exact_match(self):
        keys = {"rfc9000:4.1", "rfc9000:8.1"}
        assert normalize_tag_to_manifest_ids("rfc9000:4.1", keys) == {"rfc9000:4.1"}

    def test_a_bare_number_expands_to_nothing(self):
        keys = {"rfc9000:4.1", "rfc9000:4.6"}
        assert normalize_tag_to_manifest_ids("4", keys) == set()
        # The coarse RFC tag naming the same section still expands to both.
        assert normalize_tag_to_manifest_ids("rfc9000:4", keys) == keys

    def test_a_dotted_number_is_not_qualified(self):
        keys = {"rfc9000:4.1", "rfc9000:4.6"}
        assert normalize_tag_to_manifest_ids("4.1", keys) == set()

    def test_an_unqualified_tag_matches_only_itself_as_a_key(self):
        assert normalize_tag_to_manifest_ids("a", {"a", "b"}) == {"a"}

    def test_no_match_returns_empty(self):
        keys = {"rfc9000:4.1"}
        assert normalize_tag_to_manifest_ids("99", keys) == set()

    def test_qualified_prefix_match(self):
        keys = {"rfc9000:4.1", "rfc9000:4.1.1"}
        result = normalize_tag_to_manifest_ids("rfc9000:4", keys)
        assert result == {"rfc9000:4.1", "rfc9000:4.1.1"}


class TestExactManifestId:
    def test_an_rfc_tag_that_is_a_key_is_exact(self):
        assert exact_manifest_id("rfc9000:4.1", {"rfc9000:4.1"}) == "rfc9000:4.1"

    def test_a_dotted_number_is_not_qualified_with_the_one_prefix(self):
        assert exact_manifest_id("4.1", {"rfc9000:4.1"}) is None

    def test_a_bare_number_is_not_qualified_with_the_one_prefix(self):
        assert exact_manifest_id("6", {"rfc9000:6", "rfc9000:8"}) is None


# ---------------------------------------------------------------------------
# Parity guard: the parser must not be blind to any real rfcNNNN: tag
# ---------------------------------------------------------------------------

# A naive, deliberately dumb independent scan: any bracket that starts with
# "rfc" + digits + ":" is a candidate RFC tag, wherever it sits on the line.
# This does NOT know about comment syntax, EOL anchoring, or the
# commented-out-code guard -- it is intentionally a different, much
# simpler implementation than the parser, so the two disagreeing is
# meaningful signal rather than the same blind spot reproducing itself.
_NAIVE_RFC_TAG_SCAN_RE = re.compile(r"\[rfc\d+:")


def _naive_is_annotation(line: str) -> bool:
    """Dumb, independent restatement of the attachment rule.

    A tag annotates code when it shares the line with code, or when it opens
    its own comment. A tag reached part-way through a sentence is a citation.

    Written with string operations only -- no shared regex, no ``mask_non_code``
    -- so that it stays a genuinely separate implementation from the parser and
    the two disagreeing remains meaningful signal.
    """
    if not _NAIVE_RFC_TAG_SCAN_RE.search(line):
        return False
    stripped = line.lstrip()
    # '//' as well as '#': bgp_ser_update.ivy carries RFC tags in C++ comments
    # inside `<<< ... >>>` native blocks, and those are no more code than an
    # Ivy comment is. This guard caught the omission the first time round.
    for marker in ("#", "//"):
        if stripped.startswith(marker):
            return stripped[len(marker) :].lstrip("#/").lstrip().startswith("[")
    return True  # something precedes any comment: a code line


# Lines that are genuinely commented-out illustrative code, not real
# annotations: bgp_stack/bgp_path_attribute.ivy:515-518 (1-indexed), a
# `#`-commented-out require block ("#   - require as_values.end > 0   #
# [rfc4271:5.1.2] ..."). The leading '#' plus a second '#' before the
# bracket is exactly the commented-out-code shape parse_rfc_tags rejects
# by design (see TestRfcShapedTagAnywhereOnLine
# .test_commented_out_code_with_prose_tag_still_rejected for the same
# lines as a unit test). Keyed by 0-indexed line number to match
# RfcAnnotation.line's convention directly, so this list needs no
# off-by-one translation against what the parser reports.
# Empty from the attachment rule's landing until ticket 24. The four entries that used
# to live here were the commented-out `require` block at
# bgp_stack/bgp_path_attribute.ivy:515-518, which the naive scan flagged
# because it looked only for the bracket. `_naive_is_annotation` now rejects
# them for the same reason the parser does -- the tag does not open its comment
# -- so listing them would trip this test's own staleness assertion. Keep the
# mechanism: the next genuine parser-only exclusion belongs here, with a
# comment saying why it is not a real annotation.
#
# bgp_stack/bgp_fsm.ivy:217, 218 and 231 (1-indexed) are tag-leading lines in
# the comment block at :215-233, which a blank line closes before any code: a
# section header, so the tags annotate nothing (ticket 24). The naive scan reads one
# line at a time and cannot see the blank line that decides it.
_KNOWN_EXCLUDED_LINES: set[tuple[str, int]] = {
    ("bgp_stack/bgp_fsm.ivy", 216),
    ("bgp_stack/bgp_fsm.ivy", 217),
    ("bgp_stack/bgp_fsm.ivy", 230),
}


class TestRfcAnnotationParserParity:
    """Guard against the parser going blind to a class of real annotations again.

    The defect this module was fixed for existed because every coverage
    number this project ever published was computed *through* the
    parser, so its blind spot reproduced perfectly in every count and
    looked rigorous. It was found by accident. This test compares the
    parser against a second, independent, much dumber implementation
    (``_NAIVE_RFC_TAG_SCAN_RE``) over the real BGP corpus, so the *next*
    blind spot fails a test instead of silently under-reporting coverage
    for months.
    """

    def test_parser_sees_every_naive_rfc_tag_line(self, bgp_protocol_dir):
        missed: list[str] = []
        seen_excluded: set[tuple[str, int]] = set()

        for dirpath, _dirs, filenames in os.walk(bgp_protocol_dir):
            for fname in sorted(filenames):
                if not fname.endswith(".ivy"):
                    continue
                fpath = os.path.join(dirpath, fname)
                rel = os.path.relpath(fpath, bgp_protocol_dir)
                with open(fpath, encoding="utf-8", errors="replace") as f:
                    source = f.read()
                lines = source.split("\n")

                naive_hit_lines = {
                    i for i, line in enumerate(lines) if _naive_is_annotation(line)
                }
                if not naive_hit_lines:
                    continue

                parsed_lines = {
                    ann.line
                    for ann in parse_file_rfc_annotations(source, rel)
                    if any(re.match(r"^rfc\d+:", t) for t in ann.tags)
                }

                for i in sorted(naive_hit_lines - parsed_lines):
                    key = (rel, i)
                    if key in _KNOWN_EXCLUDED_LINES:
                        seen_excluded.add(key)
                        continue
                    missed.append(f"{rel}:{i + 1}: {lines[i].strip()}")

        assert not missed, (
            "Parser is blind to a real [rfcNNNN:...] tag the naive scan "
            "found (not in the known-excluded list) -- this is exactly "
            "the class of bug this guard exists to catch:\n" + "\n".join(missed)
        )

        # The exclusion list must earn its keep: every entry should
        # actually be hit by the naive scan on the real corpus, or it is
        # dead weight silently widening what the guard tolerates.
        stale = _KNOWN_EXCLUDED_LINES - seen_excluded
        assert not stale, (
            f"Exclusion list entries never triggered by the naive scan "
            f"(remove them, they no longer guard anything real): {sorted(stale)}"
        )
