"""Tests for which bracket labels make an RFC annotation, and is_tag_covered."""

from ivy_lsp.core.semantic.rfc_annotations import (
    is_tag_covered,
    normalize_tag_to_manifest_ids,
    parse_file_rfc_annotations,
)


class TestBareNumericRejection:
    """A bare number is a local requirement label and makes no annotation."""

    def test_bare_numeric_on_code_line_rejected(self):
        """Bare numeric on code line (payload : frame.arr # [8]) rejected."""
        source = "payload : frame.arr # [8]"
        anns = parse_file_rfc_annotations(source, "test.ivy")
        assert len(anns) == 0

    def test_bare_numeric_on_require_line_rejected(self):
        """Bare numeric on require line (require x > 0; # [1]) rejected."""
        source = "require x > 0; # [1]"
        anns = parse_file_rfc_annotations(source, "test.ivy")
        assert len(anns) == 0

    def test_standalone_bare_numeric_comment_rejected(self):
        """# [8] as a standalone bare numeric is rejected (field marker, not RFC)."""
        source = "# [8]"
        anns = parse_file_rfc_annotations(source, "test.ivy")
        assert len(anns) == 0

    def test_standalone_bare_numeric_indented_rejected(self):
        """# [8] (indented standalone bare numeric) is rejected."""
        source = "    # [8]"
        anns = parse_file_rfc_annotations(source, "test.ivy")
        assert len(anns) == 0

    def test_qualified_tag_on_code_line_accepted(self):
        """rfc9000:4.1 names a document and a section — always accepted."""
        source = "require x > 0; # [rfc9000:4.1]"
        anns = parse_file_rfc_annotations(source, "test.ivy")
        assert len(anns) == 1
        assert anns[0].tags == ["rfc9000:4.1"]

    def test_dotted_number_on_code_line_rejected(self):
        """4.1 names no document, so it is a local requirement label too."""
        source = "require x > 0; # [4.1]"
        anns = parse_file_rfc_annotations(source, "test.ivy")
        assert len(anns) == 0

    def test_mixed_bracket_keeps_only_its_rfc_tag(self):
        """Each label of a bracket is judged alone."""
        source = "require x; # [8, rfc9000:4.1]"
        anns = parse_file_rfc_annotations(source, "test.ivy")
        assert len(anns) == 1
        assert anns[0].tags == ["rfc9000:4.1"]

    def test_multi_file_lines(self):
        """Multiple lines: only genuine annotations survive."""
        source = "\n".join(
            [
                "payload : frame.arr # [1]",  # rejected: bare numeric on code
                "# [rfc9000:4.1]",  # accepted: qualified
                "require x; # [42]",  # rejected: bare numeric on code
                "    # [7]",  # rejected: standalone bare numeric
            ]
        )
        anns = parse_file_rfc_annotations(source, "test.ivy")
        assert len(anns) == 1
        assert anns[0].tags == ["rfc9000:4.1"]


class TestIsTagCovered:
    """Step 1.2: is_tag_covered wraps normalize_tag_to_manifest_ids."""

    def test_exact_match_covered(self):
        assert is_tag_covered("rfc9000:4.1", {"rfc9000:4.1", "rfc9000:8.1"})

    def test_prefix_match_covered(self):
        """Tag 'rfc9000:4' matches 'rfc9000:4.1' via prefix expansion."""
        assert is_tag_covered("rfc9000:4", {"rfc9000:4.1", "rfc9000:8.1"})

    def test_bare_number_not_covered(self):
        """Tag '4' names no document, so it reaches no manifest id."""
        assert not is_tag_covered("4", {"rfc9000:4.1", "rfc9000:8.1"})

    def test_no_match_not_covered(self):
        assert not is_tag_covered("99", {"rfc9000:4.1"})

    def test_dotted_number_not_covered(self):
        assert not is_tag_covered("4.1", {"rfc9000:4.1"})

    def test_empty_manifest_not_covered(self):
        assert not is_tag_covered("4", set())


class TestQualifiedTagAcrossDocuments:
    """A qualified tag reaches only its own document's ids."""

    def test_qualified_tag_matches_its_own_document(self):
        keys = {"rfc9000:4.1", "rfc9001:4.2"}
        assert normalize_tag_to_manifest_ids("rfc9000:4.1", keys) == {"rfc9000:4.1"}

    def test_coarse_qualified_tag_expands_inside_its_own_document(self):
        keys = {"rfc9000:4.1", "rfc9001:4.2"}
        assert normalize_tag_to_manifest_ids("rfc9000:4", keys) == {"rfc9000:4.1"}


class TestSectionTagReachesItsNamedEntries:
    """A section's named entries continue its tag with ':', its subsections with '.'."""

    def test_a_section_tag_expands_to_its_named_entries(self):
        keys = {"rfc9000:4.6:a", "rfc9000:4.6:b"}
        assert normalize_tag_to_manifest_ids("rfc9000:4.6", keys) == keys
        assert is_tag_covered("rfc9000:4.6", keys)

    def test_a_longer_section_number_is_not_a_continuation(self):
        """rfc9000:4.60's entries are not rfc9000:4.6's, by ':' or by '.'."""
        keys = {"rfc9000:4.6:a", "rfc9000:4.60:a", "rfc9000:4.60.1"}
        assert normalize_tag_to_manifest_ids("rfc9000:4.6", keys) == {"rfc9000:4.6:a"}

    def test_a_tag_that_is_a_key_stays_exact_beside_its_named_entries(self):
        """The bgp shape: rfc4271:4.2 is an entry, with named and deeper entries."""
        keys = {
            "rfc4271:4.2",
            "rfc4271:4.2:hold_timer_calc",
            "rfc4271:4.2.2",
            "rfc4271:4.2.3",
        }
        assert normalize_tag_to_manifest_ids("rfc4271:4.2", keys) == {"rfc4271:4.2"}

    def test_an_unqualified_tag_reaches_no_named_entry(self):
        assert normalize_tag_to_manifest_ids("4", {"4:a", "4.1"}) == set()
