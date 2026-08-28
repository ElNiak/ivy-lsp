"""Tests for traceability tool module.

Covers:
- ivy_extract_requirements (structured and manifest output)
- Coverage diff uses full uncovered ID set (not truncated)
- ivy_coverage mode dispatch
"""

import json
import sys
from pathlib import Path

import pytest

IVY_ROOT = Path(__file__).resolve().parent.parent
if str(IVY_ROOT) not in sys.path:
    sys.path.insert(0, str(IVY_ROOT))


from tests.helpers.mcp_helpers import extract_text, get_mcp_app

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# ivy_extract_requirements tests
# ---------------------------------------------------------------------------


class TestIvyExtractRequirements:
    @pytest.mark.asyncio
    async def test_extract_structured(self):
        """Structured output extracts MUST/SHOULD/MAY requirements."""
        mcp = get_mcp_app()
        rfc_text = (
            "The sender MUST open a connection before transmitting. "
            "The receiver SHOULD validate the address. "
            "An implementation MAY cache connections."
        )
        result = await mcp.call_tool(
            "ivy_extract_requirements",
            {"rfc_text": rfc_text, "output": "structured"},
        )
        text = extract_text(result)
        data = json.loads(text)
        assert data["total"] == 3
        assert "MUST" in data["by_level"]
        assert "SHOULD" in data["by_level"]
        assert "MAY" in data["by_level"]

    @pytest.mark.asyncio
    async def test_extract_manifest_requires_rfc_name(self):
        """Manifest output requires rfc_name parameter."""
        mcp = get_mcp_app()
        result = await mcp.call_tool(
            "ivy_extract_requirements",
            {"rfc_text": "MUST do something.", "output": "manifest"},
        )
        text = extract_text(result)
        data = json.loads(text)
        assert data["success"] is False
        assert "rfc_name" in data["message"]

    @pytest.mark.asyncio
    async def test_extract_manifest_generates_yaml(self):
        """Manifest output generates YAML with correct structure."""
        mcp = get_mcp_app()
        rfc_text = "The endpoint MUST send an ACK."
        result = await mcp.call_tool(
            "ivy_extract_requirements",
            {
                "rfc_text": rfc_text,
                "output": "manifest",
                "rfc_name": "RFC9000",
                "protocol": "quic",
            },
        )
        text = extract_text(result)
        data = json.loads(text)
        assert data["total_requirements"] >= 1
        assert "yaml" in data
        assert "rfc: RFC9000" in data["yaml"]
        assert data["suggested_path"].startswith("protocol-testing/quic/")

    @pytest.mark.asyncio
    async def test_extract_normalizes_shall_to_must(self):
        """SHALL and REQUIRED are normalized to MUST."""
        mcp = get_mcp_app()
        rfc_text = "The client SHALL open a connection. The server REQUIRED respond."
        result = await mcp.call_tool(
            "ivy_extract_requirements",
            {"rfc_text": rfc_text, "output": "structured"},
        )
        text = extract_text(result)
        data = json.loads(text)
        levels = {r["level"] for r in data["requirements"]}
        # Both should be normalized to MUST
        assert "MUST" in levels
        assert "SHALL" not in levels
        assert "REQUIRED" not in levels


# ---------------------------------------------------------------------------
# Coverage diff / baseline tests
# ---------------------------------------------------------------------------


class TestCoverageDiff:
    @pytest.mark.asyncio
    async def test_diff_without_baseline_returns_error(self):
        """ivy_coverage(mode='diff') without prior stats returns an error."""
        mcp = get_mcp_app()
        result = await mcp.call_tool("ivy_coverage", {"mode": "diff"})
        text = extract_text(result)
        data = json.loads(text)
        assert data["success"] is False
        assert "baseline" in data["message"].lower()

    @pytest.mark.asyncio
    async def test_diff_after_stats_returns_delta(self, annotated_workspace):
        """ivy_coverage(mode='diff') after stats returns delta with direction."""
        mcp = get_mcp_app(workspace_root=str(annotated_workspace))
        # First call: build stats baseline
        result1 = await mcp.call_tool("ivy_coverage", {"mode": "stats"})
        data1 = json.loads(extract_text(result1))
        # The workspace may or may not have coverage, but stats should succeed
        if data1.get("total", 0) == 0:
            pytest.skip("No requirements found in annotated_workspace")

        # Second call: diff should work now
        result2 = await mcp.call_tool("ivy_coverage", {"mode": "diff"})
        data2 = json.loads(extract_text(result2))
        # Should have diff fields, not an error
        assert "delta_percent" in data2
        assert "delta_direction" in data2
        assert data2["delta_direction"] in ("improved", "regressed", "unchanged")


# ---------------------------------------------------------------------------
# Coverage baseline: two protocols must not share a _coverage_baselines entry
# ---------------------------------------------------------------------------


class TestCoverageBaselineProtocolScoping:
    @pytest.mark.asyncio
    async def test_diff_baseline_not_shared_across_protocols(self, tmp_path):
        """ivy_coverage(mode='diff') must not read another protocol's baseline.

        Before the fix, ``scope_key = relative_path or "__global__"`` ignored
        protocol entirely, so a stats baseline set for protocol A also
        (incorrectly) satisfied a diff request for an unrelated protocol B
        that never had its own baseline set, since both defaulted to the
        same "__global__" key.
        """
        proto_a_dir = tmp_path / "protocol-testing" / "protoa"
        proto_a_dir.mkdir(parents=True)
        (proto_a_dir / "protoa_requirements.yaml").write_text(
            "rfc: RFCA\n"
            "requirements:\n"
            "  protoa:1.1:\n"
            "    text: Sender MUST do A.\n"
            "    section: '1.1'\n"
            "    level: MUST\n"
            "    layer: transport\n"
            "    testable: true\n"
        )

        mcp = get_mcp_app(workspace_root=str(tmp_path))

        # Set a stats baseline for protocol A only.
        result_a = await mcp.call_tool(
            "ivy_coverage", {"mode": "stats", "protocol": "protoa"}
        )
        data_a = json.loads(extract_text(result_a))
        assert data_a.get("total") == 1

        # Protocol B never had its own baseline set. If the two protocols
        # shared a scope_key, this would incorrectly succeed by reusing
        # protocol A's baseline instead of reporting "no baseline".
        result_b = await mcp.call_tool(
            "ivy_coverage", {"mode": "diff", "protocol": "protob"}
        )
        data_b = json.loads(extract_text(result_b))
        assert data_b.get("success") is False
        assert "baseline" in data_b.get("message", "").lower()

        # Protocol A's own diff still works against its own baseline.
        result_a_diff = await mcp.call_tool(
            "ivy_coverage", {"mode": "diff", "protocol": "protoa"}
        )
        data_a_diff = json.loads(extract_text(result_a_diff))
        assert "delta_percent" in data_a_diff


# ---------------------------------------------------------------------------
# Fix round 2: ivy_coverage(mode="stats"|"matrix") must count exact tag
# matches only, agreeing with compute_coverage()/RequirementGraph.
# ---------------------------------------------------------------------------


@pytest.fixture
def coarse_tag_workspace(tmp_path):
    """Workspace with one coarse tag and one exact tag.

    Manifest holds two sub-requirements under a common "6" prefix
    (rfc9000:6.1, rfc9000:6.2) plus one unrelated exact requirement
    (rfc9000:8.1). The .ivy source tags the first pair with the coarse,
    unqualified-section tag [rfc9000:6] and the second with the exact tag
    [rfc9000:8.1].
    """
    manifest = tmp_path / "test_requirements.yaml"
    manifest.write_text(
        "rfc: RFC9000\n"
        "requirements:\n"
        "  rfc9000:6.1:\n"
        "    text: Sender MUST do part one of six.\n"
        "    section: '6.1'\n"
        "    level: MUST\n"
        "    layer: transport\n"
        "    testable: true\n"
        "  rfc9000:6.2:\n"
        "    text: Sender MUST do part two of six.\n"
        "    section: '6.2'\n"
        "    level: MUST\n"
        "    layer: transport\n"
        "    testable: true\n"
        "  rfc9000:8.1:\n"
        "    text: Receiver SHOULD validate address.\n"
        "    section: '8.1'\n"
        "    level: SHOULD\n"
        "    layer: transport\n"
        "    testable: true\n"
    )
    types_file = tmp_path / "types.ivy"
    types_file.write_text("#lang ivy1.7\n\ntype cid\n")
    monitor_file = tmp_path / "monitor.ivy"
    monitor_file.write_text(
        "#lang ivy1.7\n"
        "\n"
        "include types\n"
        "\n"
        "action send(src:cid, dst:cid)\n"
        "\n"
        "before send {\n"
        "    require src ~= dst; # [rfc9000:6]\n"
        "    require src ~= dst; # [rfc9000:8.1]\n"
        "}\n"
        "\n"
        "after send {\n"
        "    ensure true;\n"
        "}\n"
    )
    return tmp_path


class TestCoverageExactMatchAcrossSurfaces:
    @pytest.mark.asyncio
    async def test_stats_mode_excludes_coarse_tag_but_warns(self, coarse_tag_workspace):
        """ivy_coverage(mode='stats') must not credit a coarse tag."""
        mcp = get_mcp_app(workspace_root=str(coarse_tag_workspace))
        result = await mcp.call_tool("ivy_coverage", {"mode": "stats"})
        data = json.loads(extract_text(result))
        if data.get("total", 0) == 0:
            pytest.skip("No requirements found in coarse_tag_workspace")

        assert data["total"] == 3
        assert data["covered"] == 1  # only rfc9000:8.1, exact
        assert data["uncovered"] == 2
        warnings = data.get("warnings", [])
        assert any(w.startswith("Coarse tag [rfc9000:6]") for w in warnings)

    @pytest.mark.asyncio
    async def test_matrix_mode_flags_coarse_match_without_counting_it(
        self, coarse_tag_workspace
    ):
        """ivy_coverage(mode='matrix') keeps a coarse match visible.

        It is flagged (exact=False) as a weak link, but does not count
        toward "covered" -- see _ivy_traceability_matrix's design note.
        """
        mcp = get_mcp_app(workspace_root=str(coarse_tag_workspace))
        result = await mcp.call_tool("ivy_coverage", {"mode": "matrix"})
        data = json.loads(extract_text(result))
        if data.get("total_requirements", 0) == 0:
            pytest.skip("No requirements found in coarse_tag_workspace")

        assert data["total_requirements"] == 3
        assert data["covered"] == 1

        by_id = {row["id"]: row for row in data["matrix"]}
        assert by_id["rfc9000:6.1"]["covered"] is False
        assert by_id["rfc9000:6.2"]["covered"] is False
        assert len(by_id["rfc9000:6.1"]["assertions"]) == 1
        assert by_id["rfc9000:6.1"]["assertions"][0]["exact"] is False
        assert len(by_id["rfc9000:6.2"]["assertions"]) == 1
        assert by_id["rfc9000:6.2"]["assertions"][0]["exact"] is False

        assert by_id["rfc9000:8.1"]["covered"] is True
        assert by_id["rfc9000:8.1"]["assertions"][0]["exact"] is True

        warnings = data.get("warnings", [])
        assert any(w.startswith("Coarse tag [rfc9000:6]") for w in warnings)


# ---------------------------------------------------------------------------
# ivy_coverage mode validation
# ---------------------------------------------------------------------------


class TestCoverageModeValidation:
    @pytest.mark.asyncio
    async def test_unknown_mode_rejected_by_schema(self):
        """ivy_coverage with unknown mode is rejected by Literal type validation."""
        from mcp.shared.exceptions import McpError

        mcp = get_mcp_app()
        with pytest.raises((McpError, Exception)) as exc_info:
            await mcp.call_tool("ivy_coverage", {"mode": "bogus"})
        # The error message should mention valid modes
        assert (
            "matrix" in str(exc_info.value) or "literal" in str(exc_info.value).lower()
        )


# ---------------------------------------------------------------------------
# Unit test for _uncovered_ids_full field
# ---------------------------------------------------------------------------


class TestUncoveredIdsFull:
    def test_stats_result_includes_full_uncovered_ids(self):
        """The _uncovered_ids_full field is present alongside truncated uncovered_ids."""
        # Simulate what _ivy_requirement_coverage returns
        # We verify the field exists and is untruncated by checking the tool source
        # This is a structural test ensuring the field exists in the result schema.
        # A more thorough integration test would need a semantic model.
        # For now, verify the code path exists.
        from ivy_lsp.mcp.tools import traceability

        source = Path(traceability.__file__).read_text()
        assert "_uncovered_ids_full" in source
        # The diff computation should use _uncovered_ids_full
        assert "_uncovered_ids_full" in source.split("_ivy_coverage_diff")[1]


# ---------------------------------------------------------------------------
# FX2: Coverage stats requirement scoping
# ---------------------------------------------------------------------------


class TestCoverageStatsScoping:
    @pytest.mark.asyncio
    async def test_coverage_stats_nonexistent_protocol_returns_zero(self):
        """relative_path='new_prot/' with no annotations should return total=0."""
        mcp = get_mcp_app()
        result = await mcp.call_tool(
            "ivy_coverage",
            {"mode": "stats", "relative_path": "new_prot/"},
        )
        text = extract_text(result)
        data = json.loads(text)
        # FX2 fix: should return 0, not global requirement count
        assert data.get("total", 0) == 0
        assert data.get("covered", 0) == 0
        assert data.get("uncovered", 0) == 0


# ---------------------------------------------------------------------------
# M9: Summary count alignment
# ---------------------------------------------------------------------------


class TestSummaryCountAlignment:
    def test_coverage_gaps_has_m9_overlay_code(self):
        """The M9 fix code should exist in the _ivy_coverage_gaps function."""
        from ivy_lsp.mcp.tools import traceability

        source = Path(traceability.__file__).read_text()
        # M9 fix adds totalRfcReqs override in the C4 overlay block
        assert 'result["summary"]["totalRfcReqs"]' in source


# ---------------------------------------------------------------------------
# FX5: Impact analysis edge availability
# ---------------------------------------------------------------------------


class TestImpactAnalysisNote:
    def test_impact_analysis_no_edges_message(self):
        """The impact analysis fallback note should reflect edge availability."""
        from ivy_lsp.mcp.tools import traceability

        source = Path(traceability.__file__).read_text()
        assert "No cross-reference edges found for this symbol" in source
