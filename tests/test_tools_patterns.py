"""Tests for pattern tool module.

Covers:
- Scaffold check: layers_present / layers_missing detection
- Content-marker fallback detection
- Mode validation (unknown mode -> error)
- Mode aliasing ("analyze" -> "detect")
- Mode "check" routes to scaffold
"""

import json

import pytest

from tests.helpers.mcp_helpers import extract_text, get_mcp_app

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _create_layered_workspace(tmp_path, protocol="minip"):
    """Create a workspace with some layers present for scaffold check testing."""
    prot_dir = tmp_path / "protocol-testing" / protocol / f"{protocol}_stack"
    prot_dir.mkdir(parents=True)

    # Types layer (matches {p}_types.ivy pattern)
    (prot_dir / f"{protocol}_types.ivy").write_text(
        "#lang ivy1.7\n\ntype cid\ntype pkt_num\n"
    )
    # Frame layer (matches {p}_frame.ivy with "variant " content marker)
    (prot_dir / f"{protocol}_frame.ivy").write_text(
        "#lang ivy1.7\n\ninclude minip_types\ntype frame_type = {data, ack}\n"
        "# variant dispatch\n"
    )
    # Connection layer (matches {p}_connection.ivy with "relation conn" marker)
    (prot_dir / f"{protocol}_connection.ivy").write_text(
        "#lang ivy1.7\n\ninclude minip_types\nrelation conn_open(C:cid)\n"
    )
    # Test spec (matches {p}_*_test_*.ivy with "export " marker)
    (prot_dir / f"{protocol}_server_test_basic.ivy").write_text(
        "#lang ivy1.7\n\n"
        "include minip_types\n"
        "action send(src:cid, dst:cid)\n"
        "export action send\n"
    )
    return tmp_path


# ---------------------------------------------------------------------------
# Tests: scaffold check (mode="check")
# ---------------------------------------------------------------------------


class TestScaffoldCheck:
    @pytest.mark.asyncio
    async def test_layers_present_detected(self, tmp_path):
        """Scaffold check detects which layers are present."""
        ws = _create_layered_workspace(tmp_path)
        mcp = get_mcp_app(workspace_root=str(ws))
        result = await mcp.call_tool(
            "ivy_patterns", {"protocol": "minip", "mode": "check"}
        )
        data = json.loads(extract_text(result))
        present_names = {lp["layer"] for lp in data["layers_present"]}
        assert "types" in present_names
        assert "connection" in present_names
        assert "test_specs" in present_names

    @pytest.mark.asyncio
    async def test_layers_missing_detected(self, tmp_path):
        """Scaffold check identifies missing layers."""
        ws = _create_layered_workspace(tmp_path)
        mcp = get_mcp_app(workspace_root=str(ws))
        result = await mcp.call_tool(
            "ivy_patterns", {"protocol": "minip", "mode": "check"}
        )
        data = json.loads(extract_text(result))
        # These layers are not created in _create_layered_workspace
        # and their content markers don't appear in any file
        assert "codec" in data["layers_missing"]
        assert "shim" in data["layers_missing"]
        assert "packet" in data["layers_missing"]
        # Some layers are present; verify missing count is sensible
        assert data["missing"] > 0

    @pytest.mark.asyncio
    async def test_content_marker_fallback(self, tmp_path):
        """Content marker detection works when filename pattern does not match."""
        ws = _create_layered_workspace(tmp_path)
        # Add a file that doesn't match the entities pattern by filename,
        # but contains the content marker "instance "
        prot_dir = ws / "protocol-testing" / "minip" / "minip_stack"
        (prot_dir / "minip_other.ivy").write_text(
            "#lang ivy1.7\n\ninstance idx : unbounded_sequence\n"
        )
        mcp = get_mcp_app(workspace_root=str(ws))
        result = await mcp.call_tool(
            "ivy_patterns", {"protocol": "minip", "mode": "check"}
        )
        data = json.loads(extract_text(result))
        present_names = {lp["layer"] for lp in data["layers_present"]}
        assert "entities" in present_names

    @pytest.mark.asyncio
    async def test_completeness_score(self, tmp_path):
        """Scaffold check returns a completeness score."""
        ws = _create_layered_workspace(tmp_path)
        mcp = get_mcp_app(workspace_root=str(ws))
        result = await mcp.call_tool(
            "ivy_patterns", {"protocol": "minip", "mode": "check"}
        )
        data = json.loads(extract_text(result))
        assert "completeness_score" in data
        assert 0 <= data["completeness_score"] <= 100
        assert data["present"] + data["missing"] == data["total_layers"]

    @pytest.mark.asyncio
    async def test_nonexistent_protocol_error(self, tmp_path):
        """Scaffold check returns error for nonexistent protocol directory."""
        mcp = get_mcp_app(workspace_root=str(tmp_path))
        result = await mcp.call_tool(
            "ivy_patterns", {"protocol": "nonexistent", "mode": "check"}
        )
        data = json.loads(extract_text(result))
        assert data["success"] is False
        assert "not found" in data["message"].lower()


# ---------------------------------------------------------------------------
# Tests: mode validation and aliasing
# ---------------------------------------------------------------------------


class TestModeValidation:
    @pytest.mark.asyncio
    async def test_unknown_mode_returns_error(self, tmp_path):
        """ivy_patterns with unknown mode is rejected by FastMCP arg validation."""
        import mcp.server.fastmcp.exceptions as mcp_exc

        mcp = get_mcp_app(workspace_root=str(tmp_path))
        with pytest.raises(mcp_exc.ToolError, match="Input should be"):
            await mcp.call_tool("ivy_patterns", {"protocol": "test", "mode": "bogus"})


# ---------------------------------------------------------------------------
# Tests: lines are 1-based; a pattern with no location shows 0
# ---------------------------------------------------------------------------

# 0-based: include@1, object pkt@2, instance ser@6, implement@8. No blank line
# precedes a declaration, so every detector's match starts on its own line.
_PATTERN_LINES_SOURCE = """#lang ivy1.7
include linep_types
object pkt = {
    type this = struct {
        len : u16
    }
    instance ser : serdes(this, bytes, pkt_ser, pkt_deser)
}
implement send_raw {
    call _finalize;
}
"""


async def _call_patterns_on_line_fixture(tmp_path, mode: str) -> dict:
    stack = tmp_path / "protocol-testing" / "linep" / "linep_stack"
    stack.mkdir(parents=True)
    (stack / "linep_frame.ivy").write_text(_PATTERN_LINES_SOURCE)
    mcp = get_mcp_app(workspace_root=str(tmp_path))
    result = await mcp.call_tool("ivy_patterns", {"protocol": "linep", "mode": mode})
    return json.loads(extract_text(result))


class TestPatternLinesAreOneBased:
    @pytest.mark.asyncio
    async def test_analyze_shows_real_lines_one_based_and_placeholders_as_zero(
        self, tmp_path
    ):
        data = await _call_patterns_on_line_fixture(tmp_path, "analyze")
        by_name = {(p["kind"], p["name"]): p for p in data["patterns"]}

        assert by_name[("serdes", "ser")]["line"] == 7
        assert by_name[("variants", "pkt")]["line"] == 3
        # Placeholders: the library has no single line for these. The fixture only
        # calls `_finalize` and never declares it, so its row has no line.
        assert by_name[("monitors", "_finalize")]["line"] == 0
        chain = by_name[("include_chain", "includes")]
        assert chain["line"] == 0
        assert chain["details"]["includes"] == [{"name": "linep_types", "line": 2}]

    @pytest.mark.asyncio
    async def test_validate_issue_lines_are_one_based(self, tmp_path):
        data = await _call_patterns_on_line_fixture(tmp_path, "validate")
        serdes_issues = [i for i in data["issues"] if i["pattern"] == "serdes"]

        assert serdes_issues, data["issues"]
        assert {i["line"] for i in serdes_issues} == {7}
        assert all(isinstance(i["line"], int) for i in data["issues"])


# ---------------------------------------------------------------------------
# Tests: a declaration after blank lines opens on its own line
# ---------------------------------------------------------------------------

# 1-based: include@3 after a blank line, object pkt@5 after a blank line, instance
# ser@10 after an indented blank line, implement@14 after two blank lines. The
# indented blank line is spelled in the list so no whitespace trim can drop it.
_BLANK_LINES_SOURCE = "\n".join(
    [
        "#lang ivy1.7",
        "",
        "include linep_types",
        "",
        "object pkt = {",
        "    type this = struct {",
        "        len : u16",
        "    }",
        "    ",
        "    instance ser : serdes(this, bytes, pkt_ser, pkt_deser)",
        "}",
        "",
        "",
        "implement net.recv(s : sock) {",
        "    call handle;",
        "}",
        "",
    ]
)


async def _call_patterns_on_blank_lines(tmp_path, mode: str) -> dict:
    stack = tmp_path / "protocol-testing" / "linep" / "linep_stack"
    stack.mkdir(parents=True)
    (stack / "linep_frame.ivy").write_text(_BLANK_LINES_SOURCE)
    mcp = get_mcp_app(workspace_root=str(tmp_path))
    result = await mcp.call_tool("ivy_patterns", {"protocol": "linep", "mode": mode})
    return json.loads(extract_text(result))


class TestPatternLinesAfterBlankLines:
    @pytest.mark.asyncio
    async def test_analyze_opens_each_line_on_its_declaration(self, tmp_path):
        data = await _call_patterns_on_blank_lines(tmp_path, "analyze")
        by_name = {(p["kind"], p["name"]): p for p in data["patterns"]}

        assert by_name[("variants", "pkt")]["line"] == 5
        assert by_name[("serdes", "ser")]["line"] == 10
        assert by_name[("shim", "net.recv")]["line"] == 14
        chain = by_name[("include_chain", "includes")]
        assert chain["details"]["includes"] == [{"name": "linep_types", "line": 3}]

    @pytest.mark.asyncio
    async def test_validate_issue_lines_open_on_the_declaration(self, tmp_path):
        data = await _call_patterns_on_blank_lines(tmp_path, "validate")
        serdes_issues = [i for i in data["issues"] if i["pattern"] == "serdes"]

        assert serdes_issues, data["issues"]
        assert {i["line"] for i in serdes_issues} == {10}


# ---------------------------------------------------------------------------
# Tests: a declared `_finalize` shows its declaration's line
# ---------------------------------------------------------------------------

# 1-based: the boilerplate comment@3 and the call@6 mention `_finalize` before its
# declaration@9, after a blank line.
_FINALIZE_SOURCE = "\n".join(
    [
        "#lang ivy1.7",
        "",
        "# When the test is complete, the tester calls the special action `_finalize`.",
        "",
        "after handle_open {",
        "    call _finalize;",
        "}",
        "",
        "export action _finalize = {",
        "    require true;",
        "}",
        "",
    ]
)


class TestFinalizeLine:
    @pytest.mark.asyncio
    async def test_analyze_shows_the_declarations_line(self, tmp_path):
        tests_dir = tmp_path / "protocol-testing" / "linep" / "linep_tests"
        tests_dir.mkdir(parents=True)
        (tests_dir / "linep_test_end.ivy").write_text(_FINALIZE_SOURCE)
        mcp = get_mcp_app(workspace_root=str(tmp_path))
        result = await mcp.call_tool(
            "ivy_patterns", {"protocol": "linep", "mode": "analyze"}
        )
        data = json.loads(extract_text(result))
        by_name = {(p["kind"], p["name"]): p for p in data["patterns"]}

        assert by_name[("monitors", "_finalize")]["line"] == 9
        assert by_name[("monitors", "export._finalize")]["line"] == 9
