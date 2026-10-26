"""Tests for pattern tool module.

Covers:
- Scaffold check: layers_present / layers_missing detection
- Content-marker fallback detection
- Mode validation (unknown mode -> error)
- Mode aliasing ("analyze" -> "detect")
- Mode "check" routes to scaffold
- Scaffold check: has_manifest reads the protocol's requirements manifests
- Each mode's reply keys, and the description naming them
- Scaffold: the template placeholders each file leaves unfilled
"""

import json
import re

import pytest

from tests.helpers.mcp_helpers import extract_text, get_mcp_app
from tests.helpers.pattern_fixtures import (
    entity_scaffold_call,
    pattern_call,
    write_linep,
)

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

    @staticmethod
    async def _check_with_manifest(tmp_path, rel_path, body):
        ws = _create_layered_workspace(tmp_path)
        path = ws / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body)
        mcp = get_mcp_app(workspace_root=str(ws))
        result = await mcp.call_tool(
            "ivy_patterns", {"protocol": "minip", "mode": "check"}
        )
        return json.loads(extract_text(result))

    @pytest.mark.asyncio
    async def test_a_manifest_below_the_protocols_top_folder_counts(self, tmp_path):
        data = await self._check_with_manifest(
            tmp_path,
            "protocol-testing/minip/minip_stack/minip1_requirements.yaml",
            "rfc: MINIP-1\n"
            "requirements:\n"
            "  'minip1:1':\n"
            "    text: A ping MUST be answered.\n"
            "    section: '1'\n"
            "    level: MUST\n",
        )
        assert data["has_manifest"] is True
        assert [s for s in data["suggestions"] if s["layer"] == "traceability"] == []

    @pytest.mark.asyncio
    async def test_a_manifest_listing_no_requirement_does_not_count(self, tmp_path):
        data = await self._check_with_manifest(
            tmp_path,
            "protocol-testing/minip/minip1_requirements.yaml",
            "rfc: MINIP-1\nrequirements: {}\n",
        )
        assert data["has_manifest"] is False
        (suggestion,) = [s for s in data["suggestions"] if s["layer"] == "traceability"]
        assert suggestion["suggestion"] == (
            "No requirements manifest under protocol-testing/minip/ lists a "
            "requirement: protocol-testing/minip/minip1_requirements.yaml: "
            "no requirement listed. Use ivy_extract_requirements(mode='manifest') "
            "to create one from RFC text."
        )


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


async def _call_patterns_on_line_fixture(tmp_path, mode: str) -> dict:
    # tests.helpers.pattern_fixtures.PATTERN_LINES_SOURCE gives each line.
    write_linep(tmp_path)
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


# ---------------------------------------------------------------------------
# Tests: each mode's reply, and the description that names it
# ---------------------------------------------------------------------------

# Per mode: the reply's top-level keys (less ``_context``), and the fields of each
# row of every list, or of compare's dict of kinds, that holds rows.
_REPLY_SHAPES = {
    "analyze": (
        {"success", "protocol", "mode", "summary", "patterns"},
        {"patterns": {"kind", "name", "file", "line", "details"}},
    ),
    "validate": (
        {"success", "protocol", "mode", "summary", "issues", "issue_count"},
        {"issues": {"severity", "pattern", "message", "file", "line", "related"}},
    ),
    "compare": (
        {"success", "mode", "protocol_a", "protocol_b", "patterns"},
        {"patterns": {"count_a", "count_b", "delta", "present_in_a", "present_in_b"}},
    ),
    "check": (
        {
            "protocol",
            "mode",
            "completeness_score",
            "total_layers",
            "present",
            "missing",
            "total_ivy_files",
            "has_manifest",
            "layers_present",
            "layers_missing",
            "suggestions",
        },
        {
            "layers_present": {"layer", "files"},
            "suggestions": {"layer", "priority", "suggestion"},
        },
    ),
    "scaffold": (
        {"success", "protocol", "mode", "pattern", "files", "dependencies", "layer"},
        {"files": {"template", "target", "content", "unfilled_placeholders"}},
    ),
}

# Keys a reply carries only sometimes: analyze's, when the 2 MB cap cut its rows.
_OPTIONAL_KEYS = {"analyze": {"truncated", "totalCount"}}

_VALIDATE_PASS_SENTENCE = (
    "A completed validate run is PASS; its issues carry the findings, by severity."
)


async def _call_mode_on_its_fixture(tmp_path, mode: str) -> dict:
    if mode == "check":
        _create_layered_workspace(tmp_path)
        args = {"protocol": "minip", "mode": "check"}
    else:
        args = pattern_call(tmp_path, mode)
    mcp = get_mcp_app(workspace_root=str(tmp_path))
    result = await mcp.call_tool("ivy_patterns", args)
    return json.loads(extract_text(result))


async def _description(tmp_path) -> str:
    mcp = get_mcp_app(workspace_root=str(tmp_path))
    tools = {tool.name: tool for tool in await mcp.list_tools()}
    return tools["ivy_patterns"].description


def _mode_line(description: str, mode: str) -> str:
    lines = [ln for ln in description.splitlines() if ln.startswith(f"- {mode}:")]
    assert len(lines) == 1, lines
    return lines[0]


def _mode_arrow(description: str, mode: str) -> str:
    # The reply shape alone: the prose before `->` names words such as "patterns".
    line = _mode_line(description, mode)
    assert line.count("->") == 1, line
    return line.split("->", 1)[1]


class TestReplyShapes:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", sorted(_REPLY_SHAPES))
    async def test_reply_carries_exactly_the_tables_keys(self, tmp_path, mode):
        data = await _call_mode_on_its_fixture(tmp_path, mode)
        keys, row_fields = _REPLY_SHAPES[mode]

        assert set(data) - {"_context"} == keys
        for list_key, fields in row_fields.items():
            rows = data[list_key]
            rows = list(rows.values()) if isinstance(rows, dict) else rows
            assert rows, list_key
            for row in rows:
                assert set(row) == fields, row


class TestDescriptionNamesTheReply:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", sorted(_REPLY_SHAPES))
    async def test_mode_line_names_every_key_and_row_field(self, tmp_path, mode):
        arrow = _mode_arrow(await _description(tmp_path), mode)
        keys, row_fields = _REPLY_SHAPES[mode]
        names = (keys - {"mode"}) | _OPTIONAL_KEYS.get(mode, set())
        for fields in row_fields.values():
            names |= fields

        missing = sorted(n for n in names if not re.search(rf"\b{n}\b", arrow))
        assert missing == [], arrow

    @pytest.mark.asyncio
    async def test_validate_line_names_no_valid_key(self, tmp_path):
        line = _mode_line(await _description(tmp_path), "validate")
        assert not re.search(r"\bvalid\b", line), line

    @pytest.mark.asyncio
    async def test_five_mode_lines_and_a_completed_validate_is_pass(self, tmp_path):
        description = await _description(tmp_path)
        mode_lines = re.findall(
            r"^- (?:analyze|validate|compare|check|scaffold):",
            description,
            re.MULTILINE,
        )

        assert len(mode_lines) == 5, mode_lines
        assert _VALIDATE_PASS_SENTENCE in description


# ---------------------------------------------------------------------------
# Tests: validate's monitor message names every monitor kind its check accepts
# ---------------------------------------------------------------------------


class TestValidateMonitorMessage:
    @pytest.mark.asyncio
    async def test_unmonitored_export_names_before_after_and_around(self, tmp_path):
        # The check counts a before, after or around monitor, so a message naming
        # only two of them sends the reader to the wrong fix.
        write_linep(tmp_path, unmonitored_export=True)
        mcp = get_mcp_app(workspace_root=str(tmp_path))
        result = await mcp.call_tool(
            "ivy_patterns", {"protocol": "linep", "mode": "validate"}
        )
        data = json.loads(extract_text(result))
        messages = [i["message"] for i in data["issues"] if i["pattern"] == "monitors"]

        assert messages == [
            "Exported action 'send' has no before, after or around monitor"
        ]


# ---------------------------------------------------------------------------
# Tests: scaffold names the template placeholders each file leaves unfilled
# ---------------------------------------------------------------------------


# tests.helpers.pattern_fixtures holds the template. Call A fills {role} and
# {variant_name}; call C also passes a second role and a second variant name, which
# fill nothing more; call B passes neither.
_CALL_A = {"roles": ["peer"], "variant_names": ["hello"]}
_CALL_C = {"roles": ["peer", "other"], "variant_names": ["hello", "bye"]}


async def _scaffold_entity(tmp_path, **call) -> dict:
    mcp = get_mcp_app(workspace_root=str(tmp_path))
    result = await mcp.call_tool("ivy_patterns", entity_scaffold_call(tmp_path, **call))
    data = json.loads(extract_text(result))
    assert data["success"] is True, data
    (generated,) = data["files"]
    return generated


class TestScaffoldUnfilledPlaceholders:
    @pytest.mark.asyncio
    async def test_a_filled_call_lists_the_rest_in_first_use_order(self, tmp_path):
        generated = await _scaffold_entity(tmp_path, **_CALL_A)

        assert generated["unfilled_placeholders"] == [
            {"name": "{id_type}", "description": "identifier type for endpoints"},
            {"name": "{role_b}", "description": None},
            {"name": "{variant_1}", "description": None},
            {"name": "{net_module}", "description": None},
        ]

    @pytest.mark.asyncio
    async def test_a_filled_role_inside_braces_is_not_listed(self, tmp_path):
        # The filled `{{role}}` reads as the placeholder `{peer}`: the list comes
        # from the template, not from the filled content.
        generated = await _scaffold_entity(tmp_path, **_CALL_A)
        names = [p["name"] for p in generated["unfilled_placeholders"]]

        assert "type this = {peer}" in generated["content"]
        assert "{peer}" not in names
        assert names

    @pytest.mark.asyncio
    async def test_an_unfilled_call_lists_role_and_variant_name(self, tmp_path):
        generated = await _scaffold_entity(tmp_path)

        assert "type this = {{role}}" in generated["content"]
        assert "action on_{variant_name}" in generated["content"]
        assert generated["unfilled_placeholders"] == [
            {"name": "{role}", "description": "this endpoint's role"},
            {"name": "{id_type}", "description": "identifier type for endpoints"},
            {"name": "{role_b}", "description": None},
            {"name": "{variant_name}", "description": "the frame's name"},
            {"name": "{variant_1}", "description": None},
            {"name": "{net_module}", "description": None},
        ]

    @pytest.mark.asyncio
    async def test_only_the_first_role_and_variant_name_are_filled(self, tmp_path):
        generated = await _scaffold_entity(tmp_path, **_CALL_C)
        unfilled = generated["unfilled_placeholders"]

        assert "individual other : {role_b}" in generated["content"]
        assert "action on_{variant_1}" in generated["content"]
        assert "action on_hello" in generated["content"]
        assert {"name": "{role_b}", "description": None} in unfilled
        assert {"name": "{variant_1}", "description": None} in unfilled

    @pytest.mark.asyncio
    async def test_declaration_lines_come_back_as_written(self, tmp_path):
        generated = await _scaffold_entity(tmp_path, **_CALL_A)
        declarations = [
            "#   {prot}          - protocol name",
            "#   {role}          - this endpoint's role",
            "#   {variant_name}  - the frame's name",
            "#   {id_type}       - identifier type for endpoints",
            "#   {msg_type}      - declared, used nowhere",
        ]

        lines = generated["content"].splitlines()
        assert [line for line in declarations if line not in lines] == []
        names = [p["name"] for p in generated["unfilled_placeholders"]]
        assert "{msg_type}" not in names
        assert names
