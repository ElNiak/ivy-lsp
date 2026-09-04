"""Tests for extraction-tier reporting on the MCP surface.

Task 2 stamped ``RequirementNode.extraction_tier`` ("ast" | "lexer" |
"regex") on every requirement node built from the requirement graph. This
file pins that every MCP response reporting requirement counts also reports
which tier(s) produced them, so a caller comparing two coverage numbers can
tell whether the model changed or only the extractor did.

Covers the five handlers that gained the ``extraction_tiers`` field:
``ivy_coverage`` (mode="matrix"|"stats"|"gaps"|"diff") and
``ivy_extract_requirements``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

IVY_ROOT = Path(__file__).resolve().parent.parent
if str(IVY_ROOT) not in sys.path:
    sys.path.insert(0, str(IVY_ROOT))

from ivy_lsp.core.analysis.requirement_graph import (  # noqa: E402
    RequirementGraph,
    RequirementNode,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _extract_text(result) -> str:
    if isinstance(result, dict):
        if "result" in result:
            return result["result"]
        return json.dumps(result)
    if isinstance(result, tuple):
        content_blocks = result[0]
        if len(result) > 1 and isinstance(result[1], dict) and "result" in result[1]:
            return result[1]["result"]
        result = content_blocks
    texts = []
    for block in result:
        if hasattr(block, "text"):
            texts.append(block.text)
        elif isinstance(block, dict) and "text" in block:
            texts.append(block["text"])
    return "\n".join(texts)


def _get_mcp_app(workspace_root: str, requirement_graph=None):
    from ivy_lsp.mcp.startup import start_mcp

    return start_mcp(
        workspace_root=workspace_root,
        requirement_graph=requirement_graph,
        _return_app=True,
    )


def _mixed_tier_graph() -> RequirementGraph:
    """A requirement graph with two "ast" nodes and one "lexer" node."""
    graph = RequirementGraph()
    graph.add_requirement(
        RequirementNode(
            id="/test/a.ivy:10",
            kind="require",
            formula_text="x > 0",
            line=10,
            col=0,
            file="/test/a.ivy",
            monitor_action="send",
            mixin_kind="before",
            extraction_tier="ast",
        )
    )
    graph.add_requirement(
        RequirementNode(
            id="/test/a.ivy:20",
            kind="ensure",
            formula_text="y > 0",
            line=20,
            col=0,
            file="/test/a.ivy",
            monitor_action="send",
            mixin_kind="after",
            extraction_tier="ast",
        )
    )
    graph.add_requirement(
        RequirementNode(
            id="/test/b.ivy:5",
            kind="require",
            formula_text="z > 0",
            line=5,
            col=0,
            file="/test/b.ivy",
            monitor_action="recv",
            mixin_kind="before",
            extraction_tier="lexer",
        )
    )
    return graph


def _workspace_with_manifest(tmp_path: Path) -> Path:
    """A workspace with exactly one manifest requirement.

    ``_ivy_requirement_coverage``/``_ivy_traceability_matrix`` source their
    requirement *count* from manifests or the semantic model -- never from
    the requirement graph -- so a non-empty manifest is required to reach
    the success path for "stats"/"matrix"/"diff" (diff needs total > 0 on
    both sides to avoid the "No requirements found" error branch).
    """
    manifest = tmp_path / "testproto_requirements.yaml"
    manifest.write_text(
        "rfc: RFCTEST\n"
        "requirements:\n"
        "  testproto:1.1:\n"
        "    text: Sender MUST do the thing.\n"
        "    section: '1.1'\n"
        "    level: MUST\n"
        "    layer: transport\n"
        "    testable: true\n"
    )
    return tmp_path


# ---------------------------------------------------------------------------
# ivy_coverage: matrix / stats / gaps modes
# ---------------------------------------------------------------------------


class TestCoverageExtractionTiers:
    @pytest.mark.asyncio
    async def test_matrix_mode_reports_extraction_tiers(self, tmp_path):
        """ivy_coverage(mode='matrix') response carries sorted, deduped tiers."""
        root = _workspace_with_manifest(tmp_path)
        mcp = _get_mcp_app(str(root), requirement_graph=_mixed_tier_graph())
        result = await mcp.call_tool("ivy_coverage", {"mode": "matrix"})
        data = json.loads(_extract_text(result))
        assert data.get("extraction_tiers") == ["ast", "lexer"]

    @pytest.mark.asyncio
    async def test_stats_mode_reports_extraction_tiers(self, tmp_path):
        """ivy_coverage(mode='stats') response carries sorted, deduped tiers."""
        root = _workspace_with_manifest(tmp_path)
        mcp = _get_mcp_app(str(root), requirement_graph=_mixed_tier_graph())
        result = await mcp.call_tool("ivy_coverage", {"mode": "stats"})
        data = json.loads(_extract_text(result))
        assert data.get("extraction_tiers") == ["ast", "lexer"]

    @pytest.mark.asyncio
    async def test_gaps_mode_reports_extraction_tiers(self, tmp_path):
        """ivy_coverage(mode='gaps') response carries sorted, deduped tiers."""
        root = _workspace_with_manifest(tmp_path)
        mcp = _get_mcp_app(str(root), requirement_graph=_mixed_tier_graph())
        result = await mcp.call_tool("ivy_coverage", {"mode": "gaps"})
        data = json.loads(_extract_text(result))
        assert data.get("extraction_tiers") == ["ast", "lexer"]

    @pytest.mark.asyncio
    async def test_diff_mode_reports_tiers_per_side(self, tmp_path):
        """ivy_coverage(mode='diff') reports tiers under each side's own key.

        diff compares two baselines, so it must not invent a single merged
        "extraction_tiers" value -- each side (baseline/current) reports its
        own tiers under a key namespaced to that side.
        """
        root = _workspace_with_manifest(tmp_path)
        mcp = _get_mcp_app(str(root), requirement_graph=_mixed_tier_graph())
        # First call establishes the baseline.
        stats_result = await mcp.call_tool("ivy_coverage", {"mode": "stats"})
        stats_data = json.loads(_extract_text(stats_result))
        assert stats_data.get("total", 0) > 0, "fixture must produce total > 0"

        diff_result = await mcp.call_tool("ivy_coverage", {"mode": "diff"})
        diff_data = json.loads(_extract_text(diff_result))
        assert diff_data.get("baseline_extraction_tiers") == ["ast", "lexer"]
        assert diff_data.get("current_extraction_tiers") == ["ast", "lexer"]
        assert "extraction_tiers" not in diff_data

    @pytest.mark.asyncio
    async def test_empty_graph_reports_empty_extraction_tiers(self, tmp_path):
        """An empty requirement graph -> extraction_tiers: []."""
        root = _workspace_with_manifest(tmp_path)
        mcp = _get_mcp_app(str(root), requirement_graph=RequirementGraph())
        result = await mcp.call_tool("ivy_coverage", {"mode": "stats"})
        data = json.loads(_extract_text(result))
        assert data.get("extraction_tiers") == []


class TestCoverageExtractionTiersWhenGraphUnavailable:
    """F4: extraction_tiers is None (JSON null) when the graph is unavailable.

    Distinct from ``[]``, which means a genuinely empty graph.
    ``ctx.get_req_graph()`` returns ``None`` whenever another coroutine is
    mid-build, the builder is in cooldown, or it failed permanently.
    Passing no pre-built graph against a workspace with no .ivy files
    reproduces the "build failed, now on cooldown" case of that
    deterministically: LazyAsyncBuilder.get() runs the real build once
    (returns None because there are no files to index), then serves that
    cached None for the rest of the test.
    """

    @pytest.mark.asyncio
    async def test_matrix_mode_reports_none_when_graph_unavailable(self, tmp_path):
        root = _workspace_with_manifest(tmp_path)
        mcp = _get_mcp_app(str(root))
        result = await mcp.call_tool("ivy_coverage", {"mode": "matrix"})
        data = json.loads(_extract_text(result))
        assert "extraction_tiers" in data
        assert data["extraction_tiers"] is None

    @pytest.mark.asyncio
    async def test_stats_mode_reports_none_when_graph_unavailable(self, tmp_path):
        root = _workspace_with_manifest(tmp_path)
        mcp = _get_mcp_app(str(root))
        result = await mcp.call_tool("ivy_coverage", {"mode": "stats"})
        data = json.loads(_extract_text(result))
        assert "extraction_tiers" in data
        assert data["extraction_tiers"] is None

    @pytest.mark.asyncio
    async def test_gaps_mode_reports_none_when_graph_unavailable(self, tmp_path):
        root = _workspace_with_manifest(tmp_path)
        mcp = _get_mcp_app(str(root))
        result = await mcp.call_tool("ivy_coverage", {"mode": "gaps"})
        data = json.loads(_extract_text(result))
        assert "extraction_tiers" in data
        assert data["extraction_tiers"] is None

    @pytest.mark.asyncio
    async def test_diff_mode_reports_none_per_side_when_graph_unavailable(
        self, tmp_path
    ):
        root = _workspace_with_manifest(tmp_path)
        mcp = _get_mcp_app(str(root))
        stats_result = await mcp.call_tool("ivy_coverage", {"mode": "stats"})
        stats_data = json.loads(_extract_text(stats_result))
        assert stats_data.get("total", 0) > 0, "fixture must produce total > 0"

        diff_result = await mcp.call_tool("ivy_coverage", {"mode": "diff"})
        diff_data = json.loads(_extract_text(diff_result))
        assert diff_data.get("baseline_extraction_tiers") is None
        assert diff_data.get("current_extraction_tiers") is None


# ---------------------------------------------------------------------------
# ivy_extract_requirements
# ---------------------------------------------------------------------------


class TestExtractRequirementsExtractionTiers:
    @pytest.mark.asyncio
    async def test_structured_output_reports_extraction_tiers(self, tmp_path):
        """ivy_extract_requirements(output='structured') carries tiers."""
        mcp = _get_mcp_app(str(tmp_path), requirement_graph=_mixed_tier_graph())
        result = await mcp.call_tool(
            "ivy_extract_requirements",
            {"rfc_text": "The sender MUST send data.", "output": "structured"},
        )
        data = json.loads(_extract_text(result))
        assert data.get("extraction_tiers") == ["ast", "lexer"]

    @pytest.mark.asyncio
    async def test_manifest_output_reports_extraction_tiers(self, tmp_path):
        """ivy_extract_requirements(output='manifest') carries tiers."""
        mcp = _get_mcp_app(str(tmp_path), requirement_graph=_mixed_tier_graph())
        result = await mcp.call_tool(
            "ivy_extract_requirements",
            {
                "rfc_text": "The sender MUST send data.",
                "output": "manifest",
                "rfc_name": "RFC9999",
            },
        )
        data = json.loads(_extract_text(result))
        assert data.get("extraction_tiers") == ["ast", "lexer"]

    @pytest.mark.asyncio
    async def test_empty_graph_reports_empty_extraction_tiers(self, tmp_path):
        """An empty requirement graph -> extraction_tiers: []."""
        mcp = _get_mcp_app(str(tmp_path), requirement_graph=RequirementGraph())
        result = await mcp.call_tool(
            "ivy_extract_requirements",
            {"rfc_text": "The sender MUST send data.", "output": "structured"},
        )
        data = json.loads(_extract_text(result))
        assert data.get("extraction_tiers") == []
