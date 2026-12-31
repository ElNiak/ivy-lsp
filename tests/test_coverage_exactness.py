"""Tests pinning exact-match coverage counting (Task 4).

``compute_coverage`` used to union every prefix/section-expanded manifest ID
returned by ``normalize_tag_to_manifest_ids`` into ``covered_ids``.  A single
coarse tag such as ``rfc4271:6`` therefore silently claimed credit for every
deeper requirement (``rfc4271:6.1``, ``rfc4271:6.2``, ...) even though the
annotation never named them.  Measured against the curated BGP manifest,
four such coarse tags inflated coverage by claiming entries they never
literally named, and two tags resolved to nothing at all without producing
any diagnostic.

These tests pin the corrected behaviour: coverage counts only tags that
exactly identify a manifest requirement ID, a coarse tag produces a warning
naming what it used to (incorrectly) claim, and an unresolvable tag produces
a distinctly worded warning.
"""

from ivy_lsp.core.semantic.nodes import RfcAnnotation, RfcRequirement
from ivy_lsp.core.semantic.rfc_annotations import compute_coverage


def _req(req_id: str, section: str, level: str = "MUST") -> RfcRequirement:
    return RfcRequirement(
        id=req_id,
        rfc="RFC4271",
        section=section,
        text=f"requirement {req_id}",
        level=level,
        layer="",
    )


def _ann(tag: str, line: int = 0) -> RfcAnnotation:
    return RfcAnnotation(id=f"t:{line}:0", file="t.ivy", line=line, tags=[tag])


class TestExactTagCoversExactlyOne:
    def test_exact_tag_covers_exactly_one(self):
        """A tag that literally equals a manifest key covers only that one ID."""
        reqs = {
            "rfc4271:6.1": _req("rfc4271:6.1", "6.1"),
            "rfc4271:6.2": _req("rfc4271:6.2", "6.2"),
        }
        anns = [_ann("rfc4271:6.1")]
        stats = compute_coverage(anns, reqs)
        assert stats.covered == 1
        assert stats.total == 2
        assert stats.uncovered == 1
        assert stats.warnings == []


class TestCoarseTagWarnsAndDoesNotCover:
    def test_coarse_tag_covers_zero_and_warns_naming_prior_claims(self):
        """rfc4271:6 (26 real sub-requirements) must cover zero and name them."""
        # Mirror the measured real-world shape: one coarse tag, 26 deeper
        # requirement IDs it used to (incorrectly) claim credit for.
        sub_ids = [f"rfc4271:6.{i}" for i in range(1, 27)]
        reqs = {rid: _req(rid, rid.split(":")[1]) for rid in sub_ids}
        anns = [_ann("rfc4271:6")]

        stats = compute_coverage(anns, reqs)

        assert stats.covered == 0
        assert stats.total == 26
        assert len(stats.warnings) == 1
        warning = stats.warnings[0]
        assert "rfc4271:6" in warning
        # Must name the (26) entries it used to claim, not just a count.
        for rid in sub_ids:
            assert rid in warning
        assert stats.reached_only_via_prefix == 26

    def test_coarse_tag_with_partial_exact_overlap_still_warns(self):
        """A coarse tag alongside an exact tag for one of its own targets.

        The exactly-tagged requirement is covered via its own exact tag;
        the coarse tag still warns (it is still not an exact identifier)
        but no longer contributes to ``reached_only_via_prefix`` for
        the one ID that ended up covered through the exact tag.
        """
        reqs = {
            "rfc4271:5.1": _req("rfc4271:5.1", "5.1"),
            "rfc4271:5.2": _req("rfc4271:5.2", "5.2"),
        }
        anns = [_ann("rfc4271:5.1"), _ann("rfc4271:5", line=1)]

        stats = compute_coverage(anns, reqs)

        assert stats.covered == 1  # only rfc4271:5.1, via the exact tag
        assert stats.total == 2
        # The coarse tag warning still fires for [rfc4271:5], and tells the
        # requirement the exact tag credits from the one no tag credits.
        assert stats.warnings == [
            "Coarse tag [rfc4271:5] (1 site) is not an exact requirement ID; it "
            "only resolves via prefix expansion to 2 requirement(s), none "
            "credited by this tag. Credited by no tag in this reading: "
            "['rfc4271:5.2']; credited by an exact tag elsewhere in this "
            "reading: ['rfc4271:5.1']. Use an exact tag per requirement."
        ]
        # rfc4271:5.2 is the only requirement that lost prefix-credit.
        assert stats.reached_only_via_prefix == 1


class TestSectionTagWhoseEntriesCarryNames:
    def test_it_draws_the_coarse_warning_naming_them_and_credits_neither(self):
        reqs = {
            "rfc9000:4.6:a": _req("rfc9000:4.6:a", "4.6"),
            "rfc9000:4.6:b": _req("rfc9000:4.6:b", "4.6"),
        }
        anns = [_ann("rfc9000:4.6")]

        stats = compute_coverage(anns, reqs)

        assert stats.covered == 0
        assert stats.total == 2
        assert stats.warnings == [
            "Coarse tag [rfc9000:4.6] (1 site) is not an exact requirement ID; it "
            "only resolves via prefix expansion to 2 requirement(s), none "
            "credited as covered: ['rfc9000:4.6:a', 'rfc9000:4.6:b']. Use an "
            "exact tag per requirement."
        ]


class TestUnresolvableTagWarnsDistinctly:
    def test_unresolvable_tag_produces_distinct_warning(self):
        """rfc4271:8.2.2 resolves to nothing -- exact or prefix -- in this manifest."""
        reqs = {"rfc4271:8.1": _req("rfc4271:8.1", "8.1")}
        anns = [_ann("rfc4271:8.2.2")]

        stats = compute_coverage(anns, reqs)

        assert stats.covered == 0
        assert stats.total == 1
        assert len(stats.warnings) == 1
        warning = stats.warnings[0]
        assert "rfc4271:8.2.2" in warning
        assert stats.reached_only_via_prefix == 0

    def test_unresolvable_and_coarse_warnings_are_worded_differently(self):
        """The two warning kinds must not be textually identical or interchangeable."""
        reqs = {
            "rfc4271:6.1": _req("rfc4271:6.1", "6.1"),
        }
        anns = [_ann("rfc4271:6"), _ann("rfc4271:1.1", line=1)]

        stats = compute_coverage(anns, reqs)

        assert len(stats.warnings) == 2
        coarse_warning = next(w for w in stats.warnings if "rfc4271:6" in w)
        unresolvable_warning = next(w for w in stats.warnings if "rfc4271:1.1" in w)
        assert coarse_warning != unresolvable_warning
        # Distinct wording: the coarse warning must mention what it claimed;
        # the unresolvable warning must not claim anything was matched.
        assert "rfc4271:6.1" in coarse_warning
        assert "match" in unresolvable_warning.lower()
        assert "rfc4271:6.1" not in unresolvable_warning


class TestCoverageDropSummary:
    def test_summary_line_explains_the_drop(self):
        """CoverageStats exposes a one-line summary of prefix-only credit lost."""
        sub_ids = [f"rfc4271:6.{i}" for i in range(1, 4)]
        reqs = {rid: _req(rid, rid.split(":")[1]) for rid in sub_ids}
        anns = [_ann("rfc4271:6")]

        stats = compute_coverage(anns, reqs)

        assert stats.reached_only_via_prefix == 3
        assert "3" in stats.summary_line
        assert stats.summary_line != ""

    def test_summary_line_states_the_present(self):
        reqs = {
            "rfc9000:4.6:a": _req("rfc9000:4.6:a", "4.6"),
            "rfc9000:4.6:b": _req("rfc9000:4.6:b", "4.6"),
        }
        anns = [_ann("rfc9000:4.6")]

        stats = compute_coverage(anns, reqs)

        assert stats.reached_only_via_prefix == 2
        assert stats.summary_line == (
            "2 requirement(s) reached only through coarse-tag prefix expansion "
            "are not counted as covered; coverage requires an exact tag per "
            "requirement."
        )

    def test_summary_line_empty_when_nothing_was_prefix_only(self):
        reqs = {"rfc4271:6.1": _req("rfc4271:6.1", "6.1")}
        anns = [_ann("rfc4271:6.1")]

        stats = compute_coverage(anns, reqs)

        assert stats.reached_only_via_prefix == 0
        assert stats.summary_line == ""
