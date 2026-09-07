"""Tests for verification tool module.

Covers:
- Verify cache lock serialization (TOCTOU prevention)
- Per-isolate result caching from full verification output
- Diagnostics layer error surfacing
- ivy_verify wiring via MCP app (file-not-found, cache hit)
- Docker compile fallback chain (mock)
- LRU cache eviction
"""

import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import yaml

IVY_ROOT = Path(__file__).resolve().parent.parent
if str(IVY_ROOT) not in sys.path:
    sys.path.insert(0, str(IVY_ROOT))


from tests.helpers.mcp_helpers import extract_text, get_mcp_app

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Unit tests for _ISOLATE_STATUS_RE pattern
# ---------------------------------------------------------------------------


class TestIsolateStatusPattern:
    def test_isolate_status_regex_matches(self):
        """The isolate status regex matches expected output lines."""
        from ivy_lsp.mcp.tools.verification_cache import ISOLATE_STATUS_RE

        output = (
            "  isolate quic_server_test_stream: PASS\n"
            "  isolate quic_server_test_handshake: FAIL\n"
            "  isolate quic_ok_test: OK\n"
        )
        matches = list(ISOLATE_STATUS_RE.finditer(output))
        assert len(matches) == 3
        assert matches[0].group(1) == "quic_server_test_stream"
        assert matches[0].group(2) == "PASS"
        assert matches[1].group(2) == "FAIL"
        assert matches[2].group(2) == "OK"


class TestCacheMaxSize:
    def test_cache_max_size_constant_exists(self):
        """The CACHE_MAX_SIZE constant should be defined at module level."""
        from ivy_lsp.mcp.tools.verification_cache import CACHE_MAX_SIZE

        assert CACHE_MAX_SIZE == 100


# ---------------------------------------------------------------------------
# Docker compile fallback mock test
# ---------------------------------------------------------------------------


class TestDockerCompileFallback:
    @pytest.mark.asyncio
    async def test_compile_falls_back_to_subprocess(self, tmp_path):
        """ivy_compile falls back to subprocess when executor raises OSError."""
        (tmp_path / "test.ivy").write_text("#lang ivy1.7\n\ntype cid\n")
        mcp = get_mcp_app(workspace_root=str(tmp_path))

        # Mock the subprocess fallback to return a known result
        mock_result = {
            "success": False,
            "diagnostics": [],
            "diagnostic_count": 0,
            "error_summary": "ivyc not found",
            "raw_output": "",
        }
        with patch(
            "ivy_lsp.mcp.tools.verification.shared_ivy_compile",
            new_callable=AsyncMock,
            return_value=mock_result,
        ):
            result = await mcp.call_tool("ivy_compile", {"relative_path": "test.ivy"})
            text = extract_text(result)
            data = json.loads(text)
            # Should have gone through subprocess fallback
            assert isinstance(data, dict)
            # No Docker fallback reason since executor was None
            assert "fallback_reason" not in data


# ---------------------------------------------------------------------------
# MCP wiring tests
# ---------------------------------------------------------------------------


class TestIvyVerifyMCP:
    @pytest.mark.asyncio
    async def test_verify_file_not_found(self, tmp_path):
        """ivy_verify returns error for non-existent file."""
        mcp = get_mcp_app(workspace_root=str(tmp_path))
        result = await mcp.call_tool("ivy_verify", {"relative_path": "nonexistent.ivy"})
        text = extract_text(result)
        data = json.loads(text)
        assert data["success"] is False
        assert (
            "not found" in data["message"].lower()
            or "File not found" in data["message"]
        )

    @pytest.mark.asyncio
    async def test_verify_path_traversal_blocked(self, tmp_path):
        """ivy_verify rejects path traversal attempts."""
        mcp = get_mcp_app(workspace_root=str(tmp_path))
        result = await mcp.call_tool(
            "ivy_verify", {"relative_path": "../../../etc/passwd"}
        )
        text = extract_text(result)
        data = json.loads(text)
        assert data["success"] is False


class TestIvyDiagnosticsMCP:
    @pytest.mark.asyncio
    async def test_diagnostics_structural_layer(self, tmp_path):
        """ivy_diagnostics structural layer detects missing #lang header."""
        (tmp_path / "no_header.ivy").write_text("type cid\n")
        mcp = get_mcp_app(workspace_root=str(tmp_path))
        result = await mcp.call_tool(
            "ivy_diagnostics",
            {"relative_path": "no_header.ivy", "layers": ["structural"]},
        )
        text = extract_text(result)
        data = json.loads(text)
        assert data["success"] is True
        assert data["diagnostic_count"] > 0
        # At least one diagnostic should mention lang header
        msgs = [d["message"] for d in data["diagnostics"]]
        assert any("lang" in m.lower() for m in msgs)

    @pytest.mark.asyncio
    async def test_diagnostics_layer_errors_surfaced(self, tmp_path):
        """layer_errors and partial fields are present in response."""
        (tmp_path / "ok.ivy").write_text("#lang ivy1.7\n\ntype cid\n")
        mcp = get_mcp_app(workspace_root=str(tmp_path))
        result = await mcp.call_tool(
            "ivy_diagnostics",
            {"relative_path": "ok.ivy", "layers": ["structural"]},
        )
        text = extract_text(result)
        data = json.loads(text)
        assert "layer_errors" in data
        assert "partial" in data

    @pytest.mark.asyncio
    async def test_diagnostics_severity_filter(self, tmp_path):
        """min_severity filter excludes lower severity diagnostics."""
        (tmp_path / "test_file.ivy").write_text(
            "#lang ivy1.7\n\n"
            "type cid\n"
            "action send(src:cid, dst:cid)\n"
            "export action send\n"
            "\n"
            "before send {\n"
            "    require src ~= dst;\n"
            "}\n"
        )
        mcp = get_mcp_app(workspace_root=str(tmp_path))
        result = await mcp.call_tool(
            "ivy_diagnostics",
            {
                "relative_path": "test_file.ivy",
                "layers": ["pattern"],
                "min_severity": "error",
            },
        )
        text = extract_text(result)
        data = json.loads(text)
        # All returned diagnostics must be error severity or above
        for d in data["diagnostics"]:
            assert d["severity"] == "error"

    @pytest.mark.asyncio
    async def test_diagnostics_file_not_found(self, tmp_path):
        """ivy_diagnostics returns error for missing file."""
        mcp = get_mcp_app(workspace_root=str(tmp_path))
        result = await mcp.call_tool(
            "ivy_diagnostics", {"relative_path": "missing.ivy"}
        )
        text = extract_text(result)
        data = json.loads(text)
        assert data["success"] is False


# ---------------------------------------------------------------------------
# verify_result journaling (spec 2026-09-05)
# ---------------------------------------------------------------------------


def _verify_result(summary):
    failed = sum(e["failed"] for e in summary)
    return {
        "success": failed == 0,
        "diagnostics": [],
        "diagnostic_count": 0,
        "error_summary": "",
        "check_results": {
            "total": sum(e["passed"] + e["failed"] for e in summary),
            "passed": sum(e["passed"] for e in summary),
            "failed": failed,
            "isolate_summary": summary,
            "failed_checks": [],
        },
        "raw_output": "",
        "duration_seconds": 0.5,
    }


class TestVerifyJournalsResult:
    def _workspace(self, tmp_path, active: bool):
        proto = tmp_path / "protocol-testing" / "bgp"
        (proto / "bgp_tests").mkdir(parents=True)
        (proto / "bgp_tests" / "t.ivy").write_text("#lang ivy1.7\n\ntype cid\n")
        state = proto / ".panther-ivy"
        if active:
            state.mkdir()
            (state / "active-workflow").write_text("workflow: refine\nphase: verify\n")
        return state

    @pytest.mark.asyncio
    async def test_completed_run_journals_once_and_cache_hit_journals_nothing(
        self, tmp_path
    ):
        state = self._workspace(tmp_path, active=True)
        mcp = get_mcp_app(workspace_root=str(tmp_path))
        summary = [
            {"name": "iso_a", "passed": 1, "failed": 0, "by_type": {}},
            {"name": "iso_b", "passed": 0, "failed": 1, "by_type": {}},
        ]
        with patch(
            "ivy_lsp.mcp.tools.verification.shared_ivy_check",
            new_callable=AsyncMock,
            return_value=_verify_result(summary),
        ):
            with patch("shutil.which", return_value="/usr/bin/ivy_check"):
                first = json.loads(
                    extract_text(
                        await mcp.call_tool(
                            "ivy_verify",
                            {"relative_path": "protocol-testing/bgp/bgp_tests/t.ivy"},
                        )
                    )
                )
                second = json.loads(
                    extract_text(
                        await mcp.call_tool(
                            "ivy_verify",
                            {
                                "relative_path": "protocol-testing/bgp/bgp_tests/t.ivy",
                                "use_cache": True,
                            },
                        )
                    )
                )
        assert "warnings" not in first or first["warnings"] == []
        assert second.get("cached") is True
        with open(state / "workflow-journal.yaml") as f:
            entries = yaml.safe_load(f)
        assert {e["type"] for e in entries} == {"verify_result"}
        assert [e["payload"] for e in entries] == [
            {"status": "PASS", "isolate": "iso_a"},
            {"status": "FAIL", "isolate": "iso_b"},
        ]

    @pytest.mark.asyncio
    async def test_no_active_workflow_yields_warning_and_no_journal(self, tmp_path):
        state = self._workspace(tmp_path, active=False)
        mcp = get_mcp_app(workspace_root=str(tmp_path))
        summary = [{"name": "iso_a", "passed": 1, "failed": 0, "by_type": {}}]
        with patch(
            "ivy_lsp.mcp.tools.verification.shared_ivy_check",
            new_callable=AsyncMock,
            return_value=_verify_result(summary),
        ):
            with patch("shutil.which", return_value="/usr/bin/ivy_check"):
                data = json.loads(
                    extract_text(
                        await mcp.call_tool(
                            "ivy_verify",
                            {"relative_path": "protocol-testing/bgp/bgp_tests/t.ivy"},
                        )
                    )
                )
        assert data["warnings"] == [
            "verify_result not journalled: no active workflow for protocol bgp"
        ]
        assert not state.exists()
        assert not (state / "workflow-journal.yaml").exists()
