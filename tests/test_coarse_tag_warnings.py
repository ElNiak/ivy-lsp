"""ivy_coverage's coarse and unresolvable tags: one unit, one warning per tag.

A tag site that credits nothing is a coarse tag (it reaches requirements only by
its id's prefix) or an unresolvable tag (it reaches none). ``coarse_matches``
counts one per such site, in ``stats`` and ``matrix`` alike, so it always equals
the sites the warnings name. Each distinct such tag gets one warning naming how
many sites carry it, and the warnings are sorted by tag. A coarse tag's warning
tells the requirements no tag in the reading credits from those an exact tag in
the reading already credits, by coverage's own credit: after the trivial-witness
demotion, and from the reply's own reading only. A reply carries them as
``tag_warnings`` entries (tag, kind, count, sites, text), never in ``warnings``;
each entry says the same sentence
(``tag_warning_sentence``). ``compute_coverage``, which the Language Server's
monitoring panel calls, builds the same sentences.
"""

import json
from pathlib import Path

import pytest

from ivy_lsp.core.semantic.nodes import RfcAnnotation, RfcRequirement
from ivy_lsp.core.semantic.rfc_annotations import compute_coverage, tag_warning_sentence
from tests.helpers.mcp_helpers import extract_text, get_mcp_app


def _write_manifest(root: Path, ids: list[str]) -> None:
    """Write ``test_requirements.yaml`` at *root*, listing *ids* as MUSTs."""
    lines = ["rfc: RFC9000", "requirements:"]
    for rid in ids:
        lines += [
            f"  {rid}:",
            f"    text: Sender MUST do {rid}.",
            f"    section: '{rid.split(':')[1]}'",
            "    level: MUST",
            "    layer: transport",
            "    testable: true",
        ]
    (root / "test_requirements.yaml").write_text("\n".join(lines) + "\n")


def _write_monitor(root: Path, name: str, checks: list[str]) -> None:
    """Write ``<name>.ivy``: one ``before`` monitor holding *checks*, one a line."""
    (root / "types.ivy").write_text("#lang ivy1.7\n\ntype cid\n")
    body = "".join(f"    {check}\n" for check in checks)
    (root / f"{name}.ivy").write_text(
        "#lang ivy1.7\n"
        "\n"
        "include types\n"
        "\n"
        f"action {name}_send(src:cid, dst:cid)\n"
        "\n"
        f"before {name}_send {{\n" + body + "}\n"
    )


def _check(tag: str) -> str:
    return f"require src ~= dst; # [{tag}]"


async def _reply(root: Path, mode: str, **args) -> dict:
    """One uncut ivy_coverage call on a stdio MCP app over *root*."""
    mcp = get_mcp_app(workspace_root=str(root))
    result = await mcp.call_tool("ivy_coverage", {"mode": mode, "max_items": 0, **args})
    return json.loads(extract_text(result))


def _tag_warnings(warnings: list[str]) -> list[str]:
    return [w for w in warnings if w.startswith(("Coarse tag [", "Unresolvable tag ["))]


def _tag_sentences(data: dict) -> list[str]:
    """A reply's tag warnings, each as the sentence the monitoring panel reads.

    None stays in ``warnings``: each is said once, as its entry.
    """
    assert _tag_warnings(data.get("warnings", [])) == []
    return [tag_warning_sentence(entry) for entry in data.get("tag_warnings", [])]


def _ann(tag: str, line: int, *, trivial: bool = False, file: str = "t.ivy"):
    return RfcAnnotation(
        id=f"{file}:{line}:0", file=file, line=line, tags=[tag], trivial=trivial
    )


def _reqs(ids: list[str]) -> dict[str, RfcRequirement]:
    return {
        rid: RfcRequirement(
            id=rid,
            rfc="RFC9000",
            section=rid.split(":")[1],
            text=f"requirement {rid}",
            level="MUST",
        )
        for rid in ids
    }


# One reading, every kind of warning. In file order: a coarse tag at two sites
# whose requirements an exact tag each credits (it comes first in the file and
# last in the sorted list), a coarse tag one of whose two requirements is
# credited, an unresolvable tag that sorts between two coarse ones, and a coarse
# tag none of whose requirements is credited.
_EVERY_KIND_IDS = [
    "rfc9000:4.1",
    "rfc9000:4.2",
    "rfc9000:5.1",
    "rfc9000:5.2",
    "rfc9000:6.1",
    "rfc9000:6.2",
]
_EVERY_KIND_TAGS = [
    "rfc9000:6",
    "rfc9000:6",
    "rfc9000:5.1",
    "rfc9000:5",
    "rfc9000:4.9",
    "rfc9000:4",
    "rfc9000:6.1",
    "rfc9000:6.2",
]
_NONE_CREDITED_4 = (
    "Coarse tag [rfc9000:4] (1 site) is not an exact requirement ID; it only "
    "resolves via prefix expansion to 2 requirement(s), none credited as "
    "covered: ['rfc9000:4.1', 'rfc9000:4.2']. Use an exact tag per requirement."
)
_UNRESOLVABLE_4_9 = (
    "Unresolvable tag [rfc9000:4.9] (1 site) does not match any requirement in "
    "the manifest, exactly or by prefix."
)
_SOME_CREDITED_5 = (
    "Coarse tag [rfc9000:5] (1 site) is not an exact requirement ID; it only "
    "resolves via prefix expansion to 2 requirement(s), none credited by this "
    "tag. Credited by no tag in this reading: ['rfc9000:5.2']; credited by an "
    "exact tag elsewhere in this reading: ['rfc9000:5.1']. Use an exact tag per "
    "requirement."
)
_ALL_CREDITED_6 = (
    "Coarse tag [rfc9000:6] (2 sites) is not an exact requirement ID; it only "
    "resolves via prefix expansion to 2 requirement(s), each already credited "
    "by an exact tag elsewhere in this reading: ['rfc9000:6.1', 'rfc9000:6.2']. "
    "This tag adds no coverage."
)
_EVERY_KIND_WARNINGS = [
    _NONE_CREDITED_4,
    _UNRESOLVABLE_4_9,
    _SOME_CREDITED_5,
    _ALL_CREDITED_6,
]
_NONE_CREDITED_5 = (
    "Coarse tag [rfc9000:5] (1 site) is not an exact requirement ID; it only "
    "resolves via prefix expansion to 2 requirement(s), none credited as "
    "covered: ['rfc9000:5.1', 'rfc9000:5.2']. Use an exact tag per requirement."
)


class TestOneUnitInBothModes:
    @pytest.mark.asyncio
    async def test_matrix_counts_the_sites_stats_counts(self, tmp_path):
        """One exact, one coarse and one unresolvable tag site: 2 in both modes.

        The coarse tag reaches three requirements, so a count of its links (3)
        cannot agree with the count of its sites (1) by chance.
        """
        _write_manifest(
            tmp_path, ["rfc9000:6.1", "rfc9000:6.2", "rfc9000:6.3", "rfc9000:8.1"]
        )
        _write_monitor(
            tmp_path,
            "monitor",
            [_check("rfc9000:6"), _check("rfc9000:8.1"), _check("rfc9000:1.1")],
        )

        stats = await _reply(tmp_path, "stats")
        matrix = await _reply(tmp_path, "matrix")

        assert stats["coarse_matches"] == 2
        assert matrix["coarse_matches"] == 2
        # The rows keep their coarse assertion records.
        by_id = {row["id"]: row for row in matrix["matrix"]}
        for rid in ("rfc9000:6.1", "rfc9000:6.2", "rfc9000:6.3"):
            assert [a["exact"] for a in by_id[rid]["assertions"]] == [False]

    @pytest.mark.asyncio
    async def test_on_a_protocol_with_no_requirement_matrix_counts_every_site(
        self, tmp_path
    ):
        folder = tmp_path / "protocol-testing" / "demo"
        folder.mkdir(parents=True)
        _write_monitor(folder, "demo", [_check("demo1:1.1, abc2:3.1")])

        stats = await _reply(tmp_path, "stats", protocol="demo")
        matrix = await _reply(tmp_path, "matrix", protocol="demo")

        assert stats["coarse_matches"] == 2
        assert matrix["coarse_matches"] == 2
        assert _tag_sentences(matrix) == []


class TestOneWarningPerTag:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", ["stats", "matrix"])
    async def test_each_tag_gets_one_warning_naming_its_sites_sorted_by_tag(
        self, tmp_path, mode
    ):
        _write_manifest(tmp_path, _EVERY_KIND_IDS)
        _write_monitor(tmp_path, "monitor", [_check(t) for t in _EVERY_KIND_TAGS])

        data = await _reply(tmp_path, mode)

        assert data["coarse_matches"] == 5
        assert _tag_sentences(data) == _EVERY_KIND_WARNINGS
        # The coarse tag at two sites names both.
        by_tag = {entry["tag"]: entry for entry in data["tag_warnings"]}
        assert by_tag["rfc9000:6"]["count"] == len(by_tag["rfc9000:6"]["sites"]) == 2

    def test_compute_coverage_builds_the_same_warnings(self):
        anns = [_ann(tag, line) for line, tag in enumerate(_EVERY_KIND_TAGS)]

        stats = compute_coverage(anns, _reqs(_EVERY_KIND_IDS))

        assert stats.warnings == _EVERY_KIND_WARNINGS

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", ["stats", "matrix"])
    async def test_with_no_manifest_one_warning_counts_every_site(self, tmp_path, mode):
        _write_monitor(
            tmp_path, "monitor", [_check("rfc9000:4.1"), _check("rfc9000:4.1")]
        )

        data = await _reply(tmp_path, mode)

        assert data["coarse_matches"] == 2
        assert _tag_sentences(data) == []
        assert data["warnings"][0] == (
            "2 RFC tag sites (rfc9000) name no requirement of the workspace: no "
            "requirements manifest of the workspace lists one."
        )


class TestCreditIsTheReadingsCoverage:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", ["stats", "matrix"])
    async def test_a_requirement_whose_only_exact_tag_asserts_nothing_is_uncredited(
        self, tmp_path, mode
    ):
        _write_manifest(tmp_path, ["rfc9000:5.1", "rfc9000:5.2"])
        _write_monitor(
            tmp_path,
            "monitor",
            ["require true; # [rfc9000:5.1]", _check("rfc9000:5")],
        )

        data = await _reply(tmp_path, mode)

        assert data["vacuous_requirements"] == ["rfc9000:5.1"]
        assert _tag_sentences(data) == [_NONE_CREDITED_5]

    def test_compute_coverage_takes_the_demoted_credit_too(self):
        anns = [_ann("rfc9000:5.1", 0, trivial=True), _ann("rfc9000:5", 1)]

        stats = compute_coverage(anns, _reqs(["rfc9000:5.1", "rfc9000:5.2"]))

        assert stats.warnings == [_NONE_CREDITED_5]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", ["stats", "matrix"])
    async def test_an_exact_tag_outside_a_file_scope_credits_nothing_in_it(
        self, tmp_path, mode
    ):
        _write_manifest(tmp_path, ["rfc9000:5.1", "rfc9000:5.2"])
        _write_monitor(tmp_path, "coarse", [_check("rfc9000:5")])
        _write_monitor(tmp_path, "exact", [_check("rfc9000:5.1")])

        scoped = await _reply(tmp_path, mode, relative_path="coarse.ivy")
        whole = await _reply(tmp_path, mode)

        assert scoped["scope_reading"]["read_as"] == "file"
        assert _tag_sentences(scoped) == [_NONE_CREDITED_5]
        assert _tag_sentences(whole) == [_SOME_CREDITED_5]
