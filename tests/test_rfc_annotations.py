"""Tests for RFC annotation parsing and manifest loading."""

import os
import re
import tempfile

from ivy_lsp.core.semantic.nodes import RfcAnnotation, RfcRequirement
from ivy_lsp.core.semantic.rfc_annotations import (
    CoverageStats,
    compute_coverage,
    find_manifests,
    load_requirement_manifest,
    normalize_tag_to_manifest_ids,
    parse_file_rfc_annotations,
    parse_rfc_tags,
)
from ivy_lsp.mcp.tools._helpers import infer_protocol_from_path


class TestParseRfcTags:
    def test_single_numeric_tag(self):
        assert parse_rfc_tags("    require x > 0; # [4]") == ["4"]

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
        assert parse_rfc_tags("    require x > 0; # [7]   ") == ["7"]

    def test_compound_dotted_tag(self):
        assert parse_rfc_tags("    require x > 0; # [frame:ack.sent]") == [
            "frame:ack.sent"
        ]

    def test_invalid_tag_ignored(self):
        # Tags with special chars fail the outer bracket regex entirely
        # since @ is not in [\w:.,\s]
        result = parse_rfc_tags("    require x > 0; # [valid, inv@lid]")
        assert result == []  # outer regex rejects entire bracket group

    def test_mixed_valid_and_empty_tags(self):
        # Empty entries from extra commas are filtered out
        result = parse_rfc_tags("    require x > 0; # [a, , b]")
        assert result == ["a", "b"]

    def test_three_tags(self):
        result = parse_rfc_tags("    require x; # [a, b, c]")
        assert result == ["a", "b", "c"]

    # -- C2: commented-out code filtering --

    def test_commented_out_code_skipped(self):
        """C2: Tags on commented-out code lines must not be extracted."""
        assert parse_rfc_tags("#require foo # [11]") == []

    def test_commented_out_code_with_leading_space(self):
        assert parse_rfc_tags("    #require foo # [8]") == []

    def test_pure_tag_comment_parsed(self):
        """C2: A standalone tag comment like '# [8]' should still be parsed."""
        assert parse_rfc_tags("# [8]") == ["8"]

    def test_pure_tag_comment_with_leading_space(self):
        assert parse_rfc_tags("    # [rfc9000:4.1]") == ["rfc9000:4.1"]

    def test_pure_tag_comment_multi(self):
        assert parse_rfc_tags("  # [a, b]") == ["a", "b"]

    def test_struct_field_tag_still_parsed(self):
        """C2: Tags on struct fields are parsed (filtering happens elsewhere)."""
        assert parse_rfc_tags("payload : frame.arr # [8]") == ["8"]

    def test_live_code_tag_still_parsed(self):
        assert parse_rfc_tags("require foo # [8]") == ["8"]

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

    def test_descriptive_comment_bare_numeric_still_extracted(self):
        """parse_rfc_tags extracts bare numerics; _is_rfc_annotation filters them."""
        assert parse_rfc_tags("# Some description [8]") == ["8"]

    def test_markdown_heading_with_tag_rejected(self):
        """## headings have a second '#' which triggers the commented-out code guard."""
        assert parse_rfc_tags("## Section [rfc4271:8]") == []


class TestRfcShapedTagAnywhereOnLine:
    r"""RFC-shaped tags are recognized anywhere on the line, not just at EOL.

    Both regressions were found live in the real BGP corpus:
    ``_BRACKET_RE``/``_COMMENT_TAG_RE`` anchor on ``\s*$``, so a tag
    followed by any prose -- a citation, a trailing clause, even a
    single trailing colon -- was silently invisible to every coverage
    number this project publishes. Every case below is copied verbatim
    (or trivially minimized) from real annotations in
    ``protocol-testing/bgp/bgp_stack/bgp_fsm.ivy``,
    ``bgp_utils/bgp_time.ivy``, ``bgp_stack/bgp_path_attribute.ivy``,
    ``bgp_tests/speaker_tests/*.ivy``, and ``bgp_utils/bgp_ser_update.ivy``.

    Recovery is deliberately restricted to the ``rfc\d+:`` prefix shape:
    a bare word or number (``[chris]``, ``[8]``) never matches, so this
    cannot turn a stray bracketed note into a phantom annotation -- see
    ``TestRfcShapedTagSafety`` below for the adversarial cases this is
    guarding against.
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
        line = "        require true; # [rfc4271:8.2.2:holdtimer] -- state check via bgp_time.ivy:61"
        assert parse_rfc_tags(line) == ["rfc4271:8.2.2:holdtimer"]

    def test_code_line_inline_comment_tag_then_word(self):
        """bgp_time.ivy:27 -- inline comment, tag then a trailing word."""
        line = "connect_retry_time(C) := 120;    # [rfc4271:10] suggested default"
        assert parse_rfc_tags(line) == ["rfc4271:10"]

    def test_code_line_inline_comment_descriptive_prefix_before_tag(self):
        """bgp_path_attribute.ivy:487 -- words between '#' and '[', tag at EOL.

        ``_BRACKET_RE`` requires '#' to be followed only by whitespace
        before '[', so this was invisible even though the tag itself
        sits at the true end of line.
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

    # -- Multi-bracket lines found on '#' comment lines (silent first-tag drop) --

    def test_hash_comment_two_bracket_groups_both_recovered(self):
        """bgp_speaker_test_fsm_events.ivy:3.

        Before this fix, ``_COMMENT_TAG_RE`` (single ``.search()``, end
        anchored) already matched this line -- but only captured the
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

        These lines carry a genuine ``rfc4271:...``-shaped tag, but are
        themselves inside a ``#``-commented-out block (a second '#'
        precedes the bracket). The unanchored RFC-shaped pass must
        respect the same commented-out-code guard as the legacy regex,
        applied per bracket-group -- not just once for the whole line.
        """
        lines = [
            "#   - require as_values.end > 0   # [rfc4271:5.1.2] non-empty AS_SEQUENCE segment",
            "#   - require transitive          # [rfc4271:5] well-known MUST be transitive",
            "#   - require ~optional           # [rfc4271:5] well-known = not optional",
            "#   - require ~partial            # [rfc4271:5] MUST NOT be partial for well-known",
        ]
        for line in lines:
            assert parse_rfc_tags(line) == [], line

    def test_markdown_heading_with_prose_tag_still_rejected(self):
        """A '##' heading with a non-EOL tag is still commented-out-code shaped."""
        assert parse_rfc_tags("## Section [rfc4271:8] more text") == []


class TestRfcShapedTagSafety:
    r"""Adversarial cases the ``rfc\d+:`` prefix requirement must reject.

    These are exactly the shapes that would become new phantom
    annotations if '//' lines were routed through the *permissive*
    ``_COMMENT_TAG_RE`` character class (``[\w:.,\s]+``, validated only
    by the equally permissive ``_TAG_RE``) instead of only the new
    RFC-shaped-anywhere pass. QUIC already carries annotations of this
    exact bare-word shape today (e.g. a trailing ``[chris]`` note); nothing
    about this fix may add to that set for '//' lines specifically, since
    C++ comments routinely end in an unrelated bracketed remark.
    """

    def test_cpp_comment_trailing_bracket_not_rfc_shaped_rejected(self):
        """A '//' comment ending in a non-tag bracket must not be parsed."""
        assert parse_rfc_tags("// patch res[offset]") == []

    def test_cpp_comment_bare_numeric_not_rfc_shaped_rejected(self):
        assert parse_rfc_tags("// see the buffer at index [3]") == []

    def test_cpp_comment_bare_word_not_rfc_shaped_rejected(self):
        assert parse_rfc_tags("// still not implemented [chris]") == []


class TestMergeDoesNotResurrectAmbiguousBareNumerics:
    r"""A stray bare-numeric bracket must not ride in on a real RFC tag.

    Before this fix: ``# desc [rfc4271:5] more [8]`` -- two independent
    bracket groups, not one comma-separated list -- would merge into
    ``['rfc4271:5', '8']``. Because that list is not *all* bare-numeric,
    ``_is_rfc_annotation`` accepted it via its "any non-bare-numeric tag
    keeps the whole set" rule, a rule designed for a single bracket's
    intentional comma list (e.g. ``[8, rfc9000:4.1]``, still covered by
    ``TestParseRfcTags.test_mixed_valid_and_empty_tags``-adjacent cases
    in ``TestParseFileRfcAnnotations``), not for two unrelated brackets
    that happen to share a line. "8" would then reach
    ``normalize_tag_to_manifest_ids`` and prefix-expand to every
    ``rfcNNNN:8.*`` requirement in the manifest -- a coverage-inflation
    path in the very tool whose *deflation* this module was just fixed
    for. The legacy-only bare numeral must now pass the same
    ``_is_rfc_annotation`` check it would face standing alone.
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

        _BRACKET_RE requires '#' immediately followed by '[', so it only
        reaches a bare-numeric bracket here via a genuinely separate
        second '#' -- the code-line branch has no "second comment
        marker" guard at all (unlike the comment-line branch), so this
        is the shape that actually exercises the shared merge filter on
        this branch.
        """
        line = "require x; # foo [rfc4271:5] # [8]"
        tags = parse_rfc_tags(line)
        assert tags == ["rfc4271:5"]
        assert "8" not in tags

    def test_single_bracket_comma_list_still_keeps_bare_numeric(self):
        """Regression guard: unaffected pre-existing single-bracket behavior.

        Same-bracket mixed lists (test_mixed_bare_and_qualified_accepted)
        are untouched -- only cross-bracket merging is filtered.
        """
        assert parse_rfc_tags("require x; # [8, rfc9000:4.1]") == [
            "8",
            "rfc9000:4.1",
        ]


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
        source = "require x; # [a]\ncode\nrequire y; # [b, c]"
        anns = parse_file_rfc_annotations(source, "test.ivy")
        assert len(anns) == 2
        assert anns[0].tags == ["a"]
        assert anns[1].tags == ["b", "c"]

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


class TestLoadRequirementManifest:
    def test_load_valid_manifest(self):
        try:
            import yaml
        except ImportError:
            return  # skip if PyYAML not installed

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

    def test_load_nonexistent_returns_empty(self):
        reqs = load_requirement_manifest("/nonexistent/path.yaml")
        assert reqs == {}


class TestFindManifests:
    def test_finds_manifests_in_protocol_testing(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            pt = os.path.join(tmpdir, "protocol-testing", "quic")
            os.makedirs(pt)
            manifest = os.path.join(pt, "quic_requirements.yaml")
            with open(manifest, "w") as f:
                f.write("rfc: test\n")
            results = find_manifests(tmpdir)
            assert len(results) == 1
            assert results[0] == manifest

    def test_no_protocol_testing_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            assert find_manifests(tmpdir) == []

    def test_finds_manifests_in_protocol_dir_directly(self):
        """IndexBuilder passes protocol_dir (e.g. protocol-testing/quic).

        Which has no protocol-testing/ child.  find_manifests should fall
        back to searching the root itself.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest = os.path.join(tmpdir, "rfc9000_requirements.yaml")
            with open(manifest, "w") as f:
                f.write("rfc: RFC9000\nrequirements: {}\n")
            results = find_manifests(tmpdir)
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

    def test_bare_tag_does_not_count_as_coverage_but_warns(self):
        """A bare [4] tag does not exactly identify rfc9000:4.1 -- coverage.

        Coverage counts exact tag matches only (Task 4). Superseded
        ``test_bare_tag_matches_manifest_via_normalization``, which
        asserted bare-tag prefix expansion counted as coverage: that
        assertion depended on the fixture happening to hold exactly one
        candidate under ``rfc9000:4.*``, not on the tag itself being
        precise -- the same fragility that inflated real coverage numbers.
        Bare-tag *resolution* (not coverage) is unchanged and still covered
        by TestNormalizeTagToManifestIds.test_bare_numeric_matches_prefix.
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
        assert stats.warnings[0].startswith("Coarse tag [4]")
        assert "rfc9000:4.1" in stats.warnings[0]

    def test_bare_section_tag_matches(self):
        """C4: bare [4.1] should match rfc9000:4.1."""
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
        assert stats.covered == 1  # only 4.1, not 4.6


class TestNormalizeTagToManifestIds:
    def test_exact_match(self):
        keys = {"rfc9000:4.1", "rfc9000:8.1"}
        assert normalize_tag_to_manifest_ids("rfc9000:4.1", keys) == {"rfc9000:4.1"}

    def test_bare_numeric_matches_prefix(self):
        keys = {"rfc9000:4.1", "rfc9000:4.6", "rfc9000:8.1"}
        result = normalize_tag_to_manifest_ids("4", keys)
        assert result == {"rfc9000:4.1", "rfc9000:4.6"}

    def test_bare_section_matches_exact(self):
        keys = {"rfc9000:4.1", "rfc9000:4.6"}
        result = normalize_tag_to_manifest_ids("4.1", keys)
        assert result == {"rfc9000:4.1"}

    def test_no_match_returns_empty(self):
        keys = {"rfc9000:4.1"}
        assert normalize_tag_to_manifest_ids("99", keys) == set()

    def test_qualified_prefix_match(self):
        keys = {"rfc9000:4.1", "rfc9000:4.1.1"}
        result = normalize_tag_to_manifest_ids("rfc9000:4", keys)
        assert result == {"rfc9000:4.1", "rfc9000:4.1.1"}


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
# bgp_stack/bgp_fsm.ivy:115, 116 and 121 (1-indexed) are tag-leading lines in
# the comment block at :113-126, which a blank line closes before any code: a
# section header, so the tags annotate nothing (ticket 24). The naive scan reads one line at a time
# and cannot see the blank line that decides it.
_KNOWN_EXCLUDED_LINES: set[tuple[str, int]] = {
    ("bgp_stack/bgp_fsm.ivy", 114),
    ("bgp_stack/bgp_fsm.ivy", 115),
    ("bgp_stack/bgp_fsm.ivy", 120),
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
        excluded_but_still_missing: list[str] = []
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
