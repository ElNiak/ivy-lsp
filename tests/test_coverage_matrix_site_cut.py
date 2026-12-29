"""ivy_coverage's matrix lists each row's assertion sites sorted, cut, with their total.

A matrix row's ``assertions`` is sorted exact before coarse, then by file, then by
line, in every reply, and the row always carries ``assertions_total``, the uncut
count. When ``max_items`` is above 0 each row's sites are cut to 4, whatever
``max_items`` is, after the uncut reply is preserved; ``max_items=0`` cuts nothing.
Every count is taken on the uncut lists, and the row cut is unchanged.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ivy_lsp.mcp.context import ToolContext
from ivy_lsp.mcp.server import create_mcp_app
from ivy_lsp.mcp.tools.formatters import format_tool_result
from tests.helpers.mcp_helpers import extract_text, get_mcp_app
from tests.helpers.preserved_outputs import preserved_bytes

pytestmark = pytest.mark.unit

_RFC = {"quic": "rfc9000", "bgp": "rfc4271"}

# The six sites on <rfc>:6.1, in the order the reply lists them: the exact ones
# first, then by file, then by line. The model reads them file by file, coarse
# and exact interleaved, so its own order is not this one; and file order and
# line order disagree (a_frames.ivy:9 before b_stream.ivy:8).
_SORTED_61 = [
    ("a_frames.ivy", 9, True),
    ("b_stream.ivy", 8, True),
    ("b_stream.ivy", 10, True),
    ("a_frames.ivy", 8, False),
    ("a_frames.ivy", 10, False),
    ("b_stream.ivy", 9, False),
]
# <rfc>:6.2 is credited only by the three coarse [<rfc>:6] sites.
_SORTED_62 = [
    ("a_frames.ivy", 8, False),
    ("a_frames.ivy", 10, False),
    ("b_stream.ivy", 9, False),
]

_MAX_ITEMS_TEXT = (
    "Maximum number of list items to return (default 50); 0 disables every cut. "
    "matrix: cuts the matrix rows and unasserted_ids (unasserted_total gives its "
    "full count), and each row's assertions to 4, exact first, then by file and "
    "line (assertions_total gives the full count). gaps: cuts "
    "uncoveredRfcRequirements, unguardedStateVars and orphanRequirements. diff: "
    "cuts new_gaps and recovered. stats: cuts uncovered_ids only when compact is "
    "True (uncovered_ids_total gives the full count)."
)


def _workspace(root: Path, protocol: str) -> Path:
    """Write protocol-testing/<protocol>/ with three requirements and two tagged files.

    <rfc>:6.1 has six sites (three exact, three coarse [<rfc>:6]), <rfc>:6.2 the
    three coarse ones, and <rfc>:8.1 none. Returns the protocol's folder.
    """
    rfc = _RFC[protocol]
    home = root / "protocol-testing" / protocol
    home.mkdir(parents=True)
    entries = (
        ("6.1", "Sender MUST do part one of six.", "MUST"),
        ("6.2", "Sender MUST do part two of six.", "MUST"),
        ("8.1", "Receiver SHOULD validate address.", "SHOULD"),
    )
    manifest = f"rfc: {rfc.upper()}\nrequirements:\n"
    for section, text, level in entries:
        manifest += (
            f"  {rfc}:{section}:\n"
            f"    text: {text}\n"
            f"    section: '{section}'\n"
            f"    level: {level}\n"
            "    layer: transport\n"
            "    testable: true\n"
        )
    (home / f"{protocol}_requirements.yaml").write_text(manifest)
    (home / "a_frames.ivy").write_text(
        "#lang ivy1.7\n"
        "\n"
        "type cid\n"
        "\n"
        "action send(src:cid, dst:cid)\n"
        "\n"
        "before send {\n"
        f"    require src ~= dst; # [{rfc}:6]\n"
        f"    require src ~= dst; # [{rfc}:6.1]\n"
        f"    require src ~= dst; # [{rfc}:6]\n"
        "}\n"
    )
    (home / "b_stream.ivy").write_text(
        "#lang ivy1.7\n"
        "\n"
        "type sid\n"
        "\n"
        "action recv(s:sid, t:sid)\n"
        "\n"
        "before recv {\n"
        f"    require s ~= t; # [{rfc}:6.1]\n"
        f"    require s ~= t; # [{rfc}:6]\n"
        f"    require s ~= t; # [{rfc}:6.1]\n"
        "}\n"
    )
    return home


async def _coverage(app, protocol: str, **args) -> dict:
    result = await app.call_tool("ivy_coverage", {"protocol": protocol, **args})
    return json.loads(extract_text(result))


async def _matrix(root: Path, protocol: str, **args) -> dict:
    app = get_mcp_app(workspace_root=str(root))
    return await _coverage(app, protocol, mode="matrix", **args)


async def _whole_model_matrix(root: Path, **args) -> dict:
    """A matrix with neither path nor protocol: every requirement is a row."""
    app = get_mcp_app(workspace_root=str(root))
    result = await app.call_tool("ivy_coverage", {"mode": "matrix", **args})
    return json.loads(extract_text(result))


def _rows(data: dict) -> dict[str, dict]:
    return {row["id"]: row for row in data["matrix"]}


def _sites(row: dict) -> list[tuple[str, int, bool]]:
    return [(Path(s["file"]).name, s["line"], s["exact"]) for s in row["assertions"]]


@pytest.fixture(params=sorted(_RFC))
def protocol(request) -> str:
    return request.param


class TestTheRowsSites:
    async def test_the_default_reads_four_sites_exact_first_with_the_total(
        self, tmp_path, protocol
    ):
        _workspace(tmp_path, protocol)
        rfc = _RFC[protocol]
        rows = _rows(await _matrix(tmp_path, protocol))
        assert _sites(rows[f"{rfc}:6.1"]) == _SORTED_61[:4]
        assert rows[f"{rfc}:6.1"]["assertions_total"] == 6
        assert _sites(rows[f"{rfc}:6.2"]) == _SORTED_62
        assert rows[f"{rfc}:6.2"]["assertions_total"] == 3

    async def test_the_site_cut_is_four_whatever_max_items_is(self, tmp_path, protocol):
        _workspace(tmp_path, protocol)
        rfc = _RFC[protocol]
        for max_items in (2, 10):
            rows = _rows(await _matrix(tmp_path, protocol, max_items=max_items))
            assert _sites(rows[f"{rfc}:6.1"]) == _SORTED_61[:4], max_items
            assert rows[f"{rfc}:6.1"]["assertions_total"] == 6, max_items

    async def test_zero_cuts_nothing_and_keeps_the_order(self, tmp_path, protocol):
        _workspace(tmp_path, protocol)
        rfc = _RFC[protocol]
        data = await _matrix(tmp_path, protocol, max_items=0)
        rows = _rows(data)
        assert _sites(rows[f"{rfc}:6.1"]) == _SORTED_61
        assert rows[f"{rfc}:6.1"]["assertions_total"] == 6
        assert _sites(rows[f"{rfc}:6.2"]) == _SORTED_62
        assert rows[f"{rfc}:6.2"]["assertions_total"] == 3
        # A protocol reading: 8.1, with no site in the folder, is listed by id.
        assert len(data["matrix"]) == 2
        assert data["unasserted_ids"] == [f"{rfc}:8.1"]
        assert "matrix_truncated" not in data

    async def test_a_row_with_no_site_reads_empty_with_a_zero_total(
        self, tmp_path, protocol
    ):
        _workspace(tmp_path, protocol)
        rfc = _RFC[protocol]
        for max_items in (50, 0):
            # The whole model keeps every row; a protocol reading lists 8.1 by id.
            whole_model = await _whole_model_matrix(tmp_path, max_items=max_items)
            assert whole_model["scope_reading"]["read_as"] == "whole_model", max_items
            row = _rows(whole_model)[f"{rfc}:8.1"]
            assert row["assertions"] == [], max_items
            assert row["assertions_total"] == 0, max_items
            scoped = await _matrix(tmp_path, protocol, max_items=max_items)
            assert f"{rfc}:8.1" not in _rows(scoped), max_items
            assert scoped["unasserted_ids"] == [f"{rfc}:8.1"], max_items

    async def test_the_preserved_copy_holds_every_site_sorted_with_its_total(
        self, tmp_path, protocol
    ):
        home = _workspace(tmp_path, protocol)
        rfc = _RFC[protocol]
        data = await _matrix(tmp_path, protocol)
        whole = json.loads(preserved_bytes(home, data["preserved_output"]))
        kept = _rows(whole)[f"{rfc}:6.1"]
        assert _sites(kept) == _SORTED_61
        assert kept["assertions_total"] == 6
        assert len(_rows(data)[f"{rfc}:6.1"]["assertions"]) == 4


class TestWhatTheCutLeavesAlone:
    async def test_every_count_reads_the_uncut_lists(self, tmp_path, protocol):
        _workspace(tmp_path, protocol)
        whole = await _matrix(tmp_path, protocol, max_items=0)
        cut = await _matrix(tmp_path, protocol)
        # The fixture's own figures, so the equality below is not between two
        # empty readings: 6.1 is the one exact credit, and three coarse sites
        # are read (what coarse_matches counts of them is not this test's).
        assert whole["total_requirements"] == 3
        assert whole["covered"] == 1
        assert whole["coarse_matches"] > 0
        assert whole["tag_warnings"]
        for key in (
            "total_requirements",
            "covered",
            "covered_raw",
            "uncovered",
            "coarse_matches",
            "vacuous_requirements",
            "trivial_assertions",
            "tag_warnings",
            "warnings",
            "outcome",
        ):
            assert cut.get(key) == whole.get(key), key

    async def test_the_row_cut_is_unchanged(self, tmp_path, protocol):
        _workspace(tmp_path, protocol)
        # A protocol reading's rows are the two with a site (8.1 is listed by
        # id); the row cut cuts those.
        data = await _matrix(tmp_path, protocol, max_items=1)
        assert len(data["matrix"]) == 1
        assert data["matrix_truncated"] is True
        assert data["matrix_total"] == 2
        # Rows not cut: the row cut's two keys stay away, as before.
        every_row = await _matrix(tmp_path, protocol)
        assert len(every_row["matrix"]) == 2
        assert "matrix_truncated" not in every_row
        assert "matrix_total" not in every_row

    async def test_stats_gaps_and_diff_read_as_before_and_carry_no_site(
        self, tmp_path, protocol
    ):
        _workspace(tmp_path, protocol)
        rfc = _RFC[protocol]
        app = get_mcp_app(workspace_root=str(tmp_path))
        stats = await _coverage(app, protocol, mode="stats")
        assert (stats["total"], stats["covered"], stats["uncovered"]) == (3, 1, 2)
        assert sorted(stats["uncovered_ids"]) == [f"{rfc}:6.2", f"{rfc}:8.1"]
        gaps = await _coverage(app, protocol, mode="gaps")
        assert sorted(r["id"] for r in gaps["uncoveredRfcRequirements"]) == [
            f"{rfc}:6.2",
            f"{rfc}:8.1",
        ]
        diff = await _coverage(app, protocol, mode="diff")
        assert (diff["new_gaps"], diff["recovered"]) == ([], [])
        # The new key is a matrix row's (the tests above read it there); the
        # other modes list no sites.
        for reply in (stats, gaps, diff):
            assert "assertions_total" not in json.dumps(reply)


class TestTheReplyText:
    def test_the_markdown_counts_the_rows_other_sites_from_the_total(self):
        site = {"file": "a_frames.ivy", "line": 9, "exact": True}
        md = format_tool_result(
            "ivy_coverage",
            {
                "total_requirements": 1,
                "covered": 1,
                "uncovered": 0,
                "matrix": [
                    {
                        "id": "rfc9000:6.1",
                        "level": "MUST",
                        "covered": True,
                        "assertions": [site] * 4,
                        "assertions_total": 6,
                    }
                ],
            },
        )
        assert "`a_frames.ivy:9` (+5)" in md
        assert "(+3)" not in md

    async def test_max_items_field_states_the_site_cut(self):
        app = create_mcp_app(ToolContext(root="/tmp/test-coverage-matrix-site-cut"))
        tools = {t.name: t for t in await app.list_tools()}
        schema = tools["ivy_coverage"].inputSchema["properties"]["max_items"]
        assert schema["description"] == _MAX_ITEMS_TEXT
        assert schema["default"] == 50
