"""Tests for quality tool module.

Covers:
- ivy_quality_gate function (all 3 gate levels)
- Missing #lang header detection
- Unresolved include detection
- A library include is judged by the library folder the server's includes are read from
- An include of another protocol's file, or one outside the active workspace, resolves
- One that only an unrelated protocol could answer does not
- The files that the active workspace leaves out are counted in a warning
- Minimum file count check
- Nonexistent directory error
- Unreadable file -> skipped_files
- Mode validation (unknown mode -> error)
- The manifest check reads the protocol's requirements manifests
- Each mode's reply keys, and the description naming them
- Each suggestion's line, counted from 1, and 0 for one with no location
"""

import json
import os
import re
from types import SimpleNamespace

import pytest

from ivy_lsp.core.analysis.requirement_graph import RequirementGraph
from ivy_lsp.core.indexer import include_resolver
from ivy_lsp.core.semantic.model import SemanticModel
from ivy_lsp.core.workspace.detection import WorkspaceLayer
from ivy_lsp.mcp.context import ToolContext
from ivy_lsp.mcp.server import create_mcp_app
from tests.helpers.diagnostics_tool import standalone_context
from tests.helpers.mcp_helpers import (
    create_protocol_workspace,
    extract_text,
    get_mcp_app,
)
from tests.helpers.two_protocols import server_resolver

# ---------------------------------------------------------------------------
# Tests: ivy_quality gate mode
# ---------------------------------------------------------------------------


class TestQualityGateMinimal:
    @pytest.mark.asyncio
    async def test_minimal_gate_all_pass(self, tmp_path):
        """Minimal gate passes: every file has #lang, includes resolve, >= 3 files."""
        ws = create_protocol_workspace(tmp_path)
        mcp = get_mcp_app(workspace_root=str(ws))
        result = await mcp.call_tool(
            "ivy_quality",
            {"mode": "gate", "protocol": "minip", "gate_level": "minimal"},
        )
        data = json.loads(extract_text(result))
        assert data["passed"] is True
        assert data["gate_level"] == "minimal"
        assert data["checks_passed"] == data["checks_total"]

    @pytest.mark.asyncio
    async def test_missing_lang_header_detected(self, tmp_path):
        """Minimal gate detects file missing #lang header."""
        ws = create_protocol_workspace(tmp_path)
        # Add a file without #lang header
        prot_dir = ws / "protocol-testing" / "minip" / "minip_stack"
        (prot_dir / "no_header.ivy").write_text("type bad_type\n")
        mcp = get_mcp_app(workspace_root=str(ws))
        result = await mcp.call_tool(
            "ivy_quality",
            {"mode": "gate", "protocol": "minip", "gate_level": "minimal"},
        )
        data = json.loads(extract_text(result))
        lang_check = next(c for c in data["checks"] if c["check"] == "lang_header")
        assert lang_check["passed"] is False
        assert "1 files missing" in lang_check["detail"]

    @pytest.mark.asyncio
    async def test_unresolved_include_detected(self, tmp_path):
        """Minimal gate detects unresolved includes."""
        ws = create_protocol_workspace(tmp_path)
        prot_dir = ws / "protocol-testing" / "minip" / "minip_stack"
        (prot_dir / "bad_inc.ivy").write_text(
            "#lang ivy1.7\n\ninclude nonexistent_module\n\ntype x\n"
        )
        mcp = get_mcp_app(workspace_root=str(ws))
        result = await mcp.call_tool(
            "ivy_quality",
            {"mode": "gate", "protocol": "minip", "gate_level": "minimal"},
        )
        data = json.loads(extract_text(result))
        inc_check = next(c for c in data["checks"] if c["check"] == "includes_resolve")
        assert inc_check["passed"] is False

    @staticmethod
    def _with_library_includes(tmp_path, *modules):
        """Make a protocol with one more file, which includes *modules* of a library."""
        ws = create_protocol_workspace(tmp_path)
        includes = "".join(f"include {module}\n" for module in modules)
        (ws / "protocol-testing" / "minip" / "minip_stack" / "uses.ivy").write_text(
            f"#lang ivy1.7\n\n{includes}"
        )
        return ws

    @staticmethod
    async def _unresolved(mcp):
        """Return the includes the minimal gate found unresolved, in order."""
        result = await mcp.call_tool(
            "ivy_quality", {"mode": "gate", "protocol": "minip"}
        )
        checks = json.loads(extract_text(result))["checks"]
        [check] = [c for c in checks if c["check"] == "includes_resolve"]
        assert check["passed"] is (not check["unresolved"])
        return [entry["include"] for entry in check["unresolved"]]

    @pytest.mark.asyncio
    async def test_an_include_is_looked_up_in_the_workspaces_own_library(
        self, tmp_path, monkeypatch
    ):
        """Not one that only the installed Ivy has, nor one spelt in another case."""
        monkeypatch.delenv("IVY_WORKSPACE_ROOT", raising=False)
        ws = self._with_library_includes(
            tmp_path, "house_rules", "House_rules", "order"
        )
        (ws / "library").mkdir()
        (ws / "library" / "house_rules.ivy").write_text("#lang ivy1.7\n")
        marker = {"version": 3, "standard_library": "library"}
        (ws / ".ivyworkspace").write_text(json.dumps(marker))

        assert await self._unresolved(get_mcp_app(str(ws))) == ["House_rules", "order"]

    @pytest.mark.asyncio
    async def test_a_server_with_no_resolver_asks_for_the_installed_library(
        self, tmp_path, monkeypatch
    ):
        ws = self._with_library_includes(tmp_path, "installed", "nowhere")
        library = tmp_path / "installed-ivy"
        library.mkdir()
        (library / "installed.ivy").write_text("#lang ivy1.7\n")
        monkeypatch.setattr(include_resolver, "ivy_stdlib_dir", lambda: str(library))
        _state, ctx = standalone_context(ws)

        assert ctx.include_resolver is None
        assert await self._unresolved(create_mcp_app(ctx)) == ["nowhere"]

    @pytest.mark.asyncio
    async def test_an_include_of_another_protocols_file_resolves(self, tmp_path):
        """Not one of a folder the project excludes, which no include is found in."""
        ws = self._with_library_includes(tmp_path, "peer_types", "left_out", "nowhere")
        create_protocol_workspace(ws, "peer")
        excluded = ws / "protocol-testing" / "old"
        excluded.mkdir()
        (excluded / "left_out.ivy").write_text("#lang ivy1.7\n")
        marker = {"version": 3, "exclude_paths": ["protocol-testing/old"]}
        (ws / ".ivyworkspace").write_text(json.dumps(marker))

        unresolved = await self._unresolved(get_mcp_app(str(ws)))
        assert unresolved == ["left_out", "nowhere"]

    @pytest.mark.parametrize("staged", [True, False])
    @pytest.mark.asyncio
    async def test_a_file_of_an_unrelated_protocol_resolves_no_include(
        self, tmp_path, staged
    ):
        """``minip`` lost a file whose name ``peer`` also has, and is built on ``base``.

        A server that could not stage the workspace follows the layers too.
        """
        ws = self._with_library_includes(tmp_path, "twin", "base_types", "deep_types")
        create_protocol_workspace(ws, "peer")
        create_protocol_workspace(ws, "base")
        create_protocol_workspace(ws, "deep")
        twin = "protocol-testing/{}/{}_stack/twin.ivy"
        for protocol in ("minip", "peer"):
            (ws / twin.format(protocol, protocol)).write_text("#lang ivy1.7\n")
        built_on = {"minip": ["base"], "base": ["deep"], "peer": ["minip"], "deep": []}
        layers = [
            {
                "id": name,
                "include_paths": [f"protocol-testing/{name}"],
                "depends_on": on,
            }
            for name, on in built_on.items()
        ]
        marker = {"version": 3, "workspace_layers": layers}
        (ws / ".ivyworkspace").write_text(json.dumps(marker))

        def server():
            if staged:
                return get_mcp_app(str(ws))
            return create_mcp_app(standalone_context(ws)[1])

        assert await self._unresolved(server()) == []
        (ws / twin.format("minip", "minip")).unlink()
        assert await self._unresolved(server()) == ["twin"]

    @pytest.mark.asyncio
    async def test_a_faulty_marker_leaves_the_protocols_own_files(self, tmp_path):
        """Its layers cannot be read: no other protocol's file is taken for one."""
        ws = self._with_library_includes(tmp_path, "peer_types", "minip_types")
        create_protocol_workspace(ws, "peer")
        marker = {"version": 3, "workspace_layers": [{"include_paths": []}]}
        (ws / ".ivyworkspace").write_text(json.dumps(marker))

        app = create_mcp_app(standalone_context(ws)[1])
        assert await self._unresolved(app) == ["peer_types"]

    @pytest.mark.asyncio
    async def test_minimum_files_check(self, tmp_path):
        """Minimal gate fails if < 3 .ivy files."""
        prot_dir = tmp_path / "protocol-testing" / "tiny" / "tiny_stack"
        prot_dir.mkdir(parents=True)
        (prot_dir / "tiny_types.ivy").write_text("#lang ivy1.7\n\ntype t\n")
        mcp = get_mcp_app(workspace_root=str(tmp_path))
        result = await mcp.call_tool(
            "ivy_quality",
            {"mode": "gate", "protocol": "tiny", "gate_level": "minimal"},
        )
        data = json.loads(extract_text(result))
        min_check = next(c for c in data["checks"] if c["check"] == "minimum_files")
        assert min_check["passed"] is False


class TestQualityGateUnderAnActiveWorkspace:
    """A Language Server lists its active workspace's files only."""

    @pytest.fixture
    def server(self, tmp_path):
        """``minip`` in two layers, the tests' one including the stack's files."""
        create_protocol_workspace(tmp_path)
        tests = tmp_path / "protocol-testing" / "minip" / "minip_tests"
        tests.mkdir()
        for name in ("a", "b", "c"):
            (tests / f"minip_{name}.ivy").write_text(
                "#lang ivy1.7\n\ninclude minip_types\n"
            )
        layers = [
            WorkspaceLayer(
                id=name,
                include_paths=[f"protocol-testing/minip/{name}"],
                depends_on=built_on,
            )
            for name, built_on in (
                ("minip_stack", []),
                ("minip_tests", ["minip_stack"]),
            )
        ]
        resolver = server_resolver(tmp_path, layers)
        yield SimpleNamespace(
            indexer=SimpleNamespace(
                resolver=resolver,
                workspace_root=str(tmp_path),
                requirement_graph=RequirementGraph(),
                forget_files=lambda removed: [],
            ),
            semantic_model=SemanticModel(),
            initializing=False,
            workspace_context=None,
        )
        resolver.cleanup_staging()

    @pytest.mark.parametrize(
        ("active", "warnings"),
        [
            (set(), None),
            ({"minip_stack", "minip_tests"}, None),
            (
                {"minip_tests"},
                [
                    "Not read: 3 .ivy files of protocol-testing/minip/, outside the "
                    "active workspace; ivy_workspace(action='clear') widens the answer."
                ],
            ),
        ],
    )
    @pytest.mark.asyncio
    async def test_the_files_left_out_are_counted_and_resolve_an_include(
        self, server, active, warnings
    ):
        server.indexer.resolver.set_active_workspace(active)
        app = create_mcp_app(ToolContext.from_lsp_server(server))
        reply = await app.call_tool(
            "ivy_quality", {"mode": "gate", "protocol": "minip"}
        )
        data = json.loads(extract_text(reply))

        assert data["passed"] is True, data["checks"]
        assert data.get("warnings") == warnings

    @pytest.mark.asyncio
    async def test_a_kept_answer_ends_with_a_file_outside_the_active_workspace(
        self, server, tmp_path
    ):
        """The gate looked the file up although the active workspace leaves it out."""
        server.indexer.resolver.set_active_workspace({"minip_tests"})
        app = create_mcp_app(ToolContext.from_lsp_server(server))

        async def gate():
            call = {"mode": "gate", "protocol": "minip"}
            return json.loads(extract_text(await app.call_tool("ivy_quality", call)))

        assert (await gate())["passed"] is True
        assert "recovered_from" in await gate()
        stack = tmp_path / "protocol-testing" / "minip" / "minip_stack"
        (stack / "minip_types.ivy").unlink()

        again = await gate()
        assert "recovered_from" not in again
        [check] = [c for c in again["checks"] if c["check"] == "includes_resolve"]
        assert {entry["include"] for entry in check["unresolved"]} == {"minip_types"}


class TestQualityGateStandard:
    @pytest.mark.asyncio
    async def test_standard_gate_includes_extra_checks(self, tmp_path):
        """Standard gate includes test_specs_exist, monitors_exist, exports_exist."""
        ws = create_protocol_workspace(tmp_path)
        mcp = get_mcp_app(workspace_root=str(ws))
        result = await mcp.call_tool(
            "ivy_quality",
            {"mode": "gate", "protocol": "minip", "gate_level": "standard"},
        )
        data = json.loads(extract_text(result))
        check_names = {c["check"] for c in data["checks"]}
        assert "test_specs_exist" in check_names
        assert "monitors_exist" in check_names
        assert "exports_exist" in check_names


class TestQualityGateComprehensive:
    @pytest.mark.asyncio
    async def test_comprehensive_gate_includes_manifest_check(self, tmp_path):
        """Comprehensive gate checks for manifest and annotations."""
        ws = create_protocol_workspace(tmp_path)
        mcp = get_mcp_app(workspace_root=str(ws))
        result = await mcp.call_tool(
            "ivy_quality",
            {"mode": "gate", "protocol": "minip", "gate_level": "comprehensive"},
        )
        data = json.loads(extract_text(result))
        check_names = {c["check"] for c in data["checks"]}
        assert "manifest_exists" in check_names
        assert "annotations_exist" in check_names


class TestQualityGateErrors:
    @pytest.mark.asyncio
    async def test_nonexistent_directory_error(self, tmp_path):
        """Gate returns error for nonexistent protocol directory."""
        mcp = get_mcp_app(workspace_root=str(tmp_path))
        result = await mcp.call_tool(
            "ivy_quality",
            {"mode": "gate", "protocol": "nonexistent", "gate_level": "minimal"},
        )
        data = json.loads(extract_text(result))
        assert data["success"] is False
        assert "not found" in data["message"].lower()

    @pytest.mark.asyncio
    async def test_unreadable_file_skipped(self, tmp_path):
        """Unreadable files are skipped and reported in skipped_files."""
        ws = create_protocol_workspace(tmp_path)
        prot_dir = ws / "protocol-testing" / "minip" / "minip_stack"
        bad_file = prot_dir / "unreadable.ivy"
        bad_file.write_text("#lang ivy1.7\n\ntype t\n")
        bad_file.chmod(0o000)

        try:
            mcp = get_mcp_app(workspace_root=str(ws))
            result = await mcp.call_tool(
                "ivy_quality",
                {"mode": "gate", "protocol": "minip", "gate_level": "minimal"},
            )
            data = json.loads(extract_text(result))
            # The file should be skipped (not crash)
            if "skipped_files" in data:
                assert any("unreadable" in f for f in data["skipped_files"])
        finally:
            bad_file.chmod(0o644)


class TestQualityModeValidation:
    @pytest.mark.asyncio
    async def test_unknown_mode_rejected_by_schema(self, tmp_path):
        """ivy_quality with unknown mode is rejected by Literal type validation."""
        from mcp.shared.exceptions import McpError

        mcp = get_mcp_app(workspace_root=str(tmp_path))
        with pytest.raises((McpError, Exception)) as exc_info:
            await mcp.call_tool("ivy_quality", {"mode": "bogus"})
        # The error should reference valid modes
        assert "gate" in str(exc_info.value) or "literal" in str(exc_info.value).lower()


# ---------------------------------------------------------------------------
# Tests: the suggestions line is 1-based at the tool, 0-based at the handler
# ---------------------------------------------------------------------------


async def _suggest_with_handler_spy(args: dict) -> tuple[dict, dict]:
    """Call ivy_quality(suggestions) and return (result, params the handler got).

    The shared handler also serves the Language Server's 0-based
    ``ivy/smartSuggestions`` request; the spy wraps the real one.
    """
    from unittest.mock import patch

    from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel
    from ivy_lsp.lsp import viz_suggestions
    from ivy_lsp.mcp.startup import start_mcp

    mcp = start_mcp(
        workspace_root="/tmp/test-workspace",
        requirement_graph=ScopedRequirementModel(),
        _return_app=True,
    )
    real = viz_suggestions.handle_smart_suggestions
    with patch(
        "ivy_lsp.lsp.viz_suggestions.handle_smart_suggestions", wraps=real
    ) as spy:
        result = await mcp.call_tool("ivy_quality", {"mode": "suggestions", **args})
    (_server, params), _ = spy.call_args
    return json.loads(extract_text(result)), params


class TestSuggestionsLineIsOneBased:
    @pytest.mark.asyncio
    async def test_a_one_based_line_reaches_the_handler_zero_based(self):
        result, handler_params = await _suggest_with_handler_spy({"line": 10})

        assert handler_params["line"] == 9
        assert result["context"]["line"] == 10

    @pytest.mark.asyncio
    async def test_no_line_echoes_zero(self):
        result, handler_params = await _suggest_with_handler_spy({})

        assert "line" not in handler_params
        assert result["context"]["line"] == 0


# ---------------------------------------------------------------------------
# Tests: a suggestions path that names no file is refused
# ---------------------------------------------------------------------------


async def _suggest_at(root, relative_path: str) -> dict:
    """Call ivy_quality(suggestions) at *relative_path* in a workspace at *root*."""
    from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel
    from ivy_lsp.mcp.startup import start_mcp

    mcp = start_mcp(
        workspace_root=str(root),
        requirement_graph=ScopedRequirementModel(),
        _return_app=True,
    )
    result = await mcp.call_tool(
        "ivy_quality", {"mode": "suggestions", "relative_path": relative_path}
    )
    return json.loads(extract_text(result))


def _assert_file_not_found(data: dict, detail: str) -> None:
    from ivy_lsp.mcp import outcome as _outcome

    assert data["success"] is False
    assert "suggestions" not in data
    outcome = data["outcome"]
    assert outcome["tool"] == "ivy_quality"
    assert outcome["status"] == _outcome.ERROR
    assert outcome["reason"] == "file_not_found"
    assert data["message"] == detail
    assert outcome["detail"] == detail


class TestSuggestionsRefuseAPathNamingNoFile:
    @pytest.mark.asyncio
    async def test_a_relative_path_naming_no_file_names_both_places(self, tmp_path):
        given = "nope/quic_frame.ivy"
        data = await _suggest_at(tmp_path, given)
        first = os.path.join(str(tmp_path), given)
        second = os.path.join(str(tmp_path), "protocol-testing", given)
        _assert_file_not_found(
            data,
            f"{given} names no file: tried {first} and {second}, and neither exists.",
        )

    @pytest.mark.asyncio
    async def test_an_absolute_path_naming_no_file_names_one_place(self, tmp_path):
        given = str(tmp_path / "nope" / "quic_frame.ivy")
        data = await _suggest_at(tmp_path, given)
        _assert_file_not_found(
            data, f"{given} names no file: tried {given}, which does not exist."
        )

    @pytest.mark.asyncio
    async def test_a_directory_under_protocol_testing_is_refused(self, tmp_path):
        (tmp_path / "protocol-testing" / "p" / "p_stack").mkdir(parents=True)
        given = "p/p_stack"
        data = await _suggest_at(tmp_path, given)
        first = os.path.join(str(tmp_path), given)
        second = os.path.join(str(tmp_path), "protocol-testing", given)
        _assert_file_not_found(
            data,
            f"{given} names no file: tried {first}, which does not exist, "
            f"and {second}, which is a directory.",
        )

    @pytest.mark.asyncio
    async def test_a_directory_at_the_first_place_names_that_place_alone(
        self, tmp_path
    ):
        (tmp_path / "protocol-testing" / "p" / "p_stack").mkdir(parents=True)
        given = "protocol-testing/p/p_stack"
        data = await _suggest_at(tmp_path, given)
        first = os.path.join(str(tmp_path), given)
        _assert_file_not_found(
            data, f"{given} names no file: tried {first}, which is a directory."
        )

    @pytest.mark.asyncio
    async def test_a_file_named_without_the_protocol_testing_prefix_is_read(
        self, tmp_path
    ):
        stack = tmp_path / "protocol-testing" / "p" / "p_stack"
        stack.mkdir(parents=True)
        (stack / "p_conn.ivy").write_text("#lang ivy1.7\n")
        data = await _suggest_at(tmp_path, "p/p_stack/p_conn.ivy")
        assert data.get("success") is not False
        assert "suggestions" in data


class TestQualityGateCountsRfcTags:
    """Check 8 counts the RFC tags the coverage stores read, nothing else."""

    @staticmethod
    async def _annotations_check(tmp_path, require_line):
        ws = create_protocol_workspace(tmp_path)
        test_file = ws / "protocol-testing" / "minip" / "minip_stack"
        test_file = test_file / "minip_test_basic.ivy"
        text = test_file.read_text()
        test_file.write_text(text.replace("    require src ~= dst;\n", require_line))
        mcp = get_mcp_app(workspace_root=str(ws))
        result = await mcp.call_tool(
            "ivy_quality",
            {"mode": "gate", "protocol": "minip", "gate_level": "comprehensive"},
        )
        data = json.loads(extract_text(result))
        (check,) = [c for c in data["checks"] if c["check"] == "annotations_exist"]
        return check

    @pytest.mark.asyncio
    async def test_a_local_requirement_label_is_no_rfc_tag(self, tmp_path):
        check = await self._annotations_check(
            tmp_path, "    require src ~= dst; # [8]\n"
        )
        assert check["passed"] is False
        assert check["detail"] == "0 RFC tags found"

    @pytest.mark.asyncio
    async def test_an_rfc_tag_counts(self, tmp_path):
        check = await self._annotations_check(
            tmp_path, "    require src ~= dst; # [rfc9000:4.1]\n"
        )
        assert check["passed"] is True
        assert check["detail"] == "1 RFC tags found"

    @pytest.mark.asyncio
    async def test_a_commented_out_assertions_tag_counts_for_nothing(self, tmp_path):
        check = await self._annotations_check(
            tmp_path, "    #require src ~= dst; # [rfc9000:4.1]\n"
        )
        assert check["passed"] is False
        assert check["detail"] == "0 RFC tags found"


_MINIP_MANIFEST = "protocol-testing/minip/minip1_requirements.yaml"

_ONE_REQUIREMENT = (
    "rfc: MINIP-1\n"
    "requirements:\n"
    "  'minip1:1':\n"
    "    text: A ping MUST be answered.\n"
    "    section: '1'\n"
    "    level: MUST\n"
)

_NO_SECTION = (
    "rfc: MINIP-1\n"
    "requirements:\n"
    "  'minip1:1':\n"
    "    text: A ping MUST be answered.\n"
    "    level: MUST\n"
)

_NO_REQUIREMENT = "rfc: MINIP-1\nrequirements: {}\n"


class TestQualityGateReadsRequirementsManifests:
    """Check 7 passes on a requirements manifest of the protocol that lists one."""

    @staticmethod
    async def _gate(tmp_path, manifests):
        ws = create_protocol_workspace(tmp_path)
        test_file = ws / "protocol-testing" / "minip" / "minip_stack"
        test_file = test_file / "minip_test_basic.ivy"
        text = test_file.read_text()
        test_file.write_text(
            text.replace(
                "    require src ~= dst;\n", "    require src ~= dst; # [minip1:1]\n"
            )
        )
        for rel_path, body in manifests.items():
            path = ws / rel_path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(body)
        mcp = get_mcp_app(workspace_root=str(ws))
        result = await mcp.call_tool(
            "ivy_quality",
            {"mode": "gate", "protocol": "minip", "gate_level": "comprehensive"},
        )
        return json.loads(extract_text(result))

    @staticmethod
    def _manifest_check(data):
        (check,) = [c for c in data["checks"] if c["check"] == "manifest_exists"]
        return check

    @pytest.mark.asyncio
    async def test_a_manifest_listing_a_requirement_passes_the_gate(self, tmp_path):
        data = await self._gate(tmp_path, {_MINIP_MANIFEST: _ONE_REQUIREMENT})
        check = self._manifest_check(data)
        assert check["passed"] is True
        assert check["detail"] == (
            "1 requirements manifest: "
            "protocol-testing/minip/minip1_requirements.yaml (1 requirements)"
        )
        assert [c["check"] for c in data["checks"] if not c["passed"]] == []
        assert data["passed"] is True
        assert data["checks_passed"] == data["checks_total"] == 8

    @pytest.mark.asyncio
    async def test_no_manifest_fails(self, tmp_path):
        check = self._manifest_check(await self._gate(tmp_path, {}))
        assert check["passed"] is False
        assert check["detail"] == (
            "No requirements manifest under protocol-testing/minip/"
        )

    @pytest.mark.asyncio
    async def test_a_sibling_protocols_manifest_does_not_count(self, tmp_path):
        data = await self._gate(
            tmp_path,
            {"protocol-testing/quic/rfc9000_requirements.yaml": _ONE_REQUIREMENT},
        )
        check = self._manifest_check(data)
        assert check["passed"] is False
        assert check["detail"] == (
            "No requirements manifest under protocol-testing/minip/"
        )

    @pytest.mark.asyncio
    async def test_a_manifest_listing_no_requirement_fails(self, tmp_path):
        data = await self._gate(tmp_path, {_MINIP_MANIFEST: _NO_REQUIREMENT})
        check = self._manifest_check(data)
        assert check["passed"] is False
        assert check["detail"] == (
            "No requirements manifest under protocol-testing/minip/ lists a "
            "requirement: protocol-testing/minip/minip1_requirements.yaml: "
            "no requirement listed"
        )

    @pytest.mark.asyncio
    async def test_a_validation_warning_is_named_and_does_not_fail(self, tmp_path):
        data = await self._gate(tmp_path, {_MINIP_MANIFEST: _NO_SECTION})
        check = self._manifest_check(data)
        assert check["passed"] is True
        assert check["detail"] == (
            "1 requirements manifest: "
            "protocol-testing/minip/minip1_requirements.yaml (1 requirements)"
            " — 1 validation warnings, the first: "
            "protocol-testing/minip/minip1_requirements.yaml: "
            "minip1:1: missing or empty 'section' field"
        )


# ---------------------------------------------------------------------------
# Tests: each mode's reply, each suggestion's line, and the description
# ---------------------------------------------------------------------------

# Per mode: the reply's top-level keys (less ``_context``), the keys a reply
# carries only sometimes, and the fields of each row it holds. A suggestion's
# fields depend on its type: the three types the tool returns.
_SUGGESTION_FIELDS = {
    "uncovered_action": {
        "type",
        "name",
        "protocol",
        "file",
        "line",
        "reason",
        "priority",
    },
    "unguarded_state": {
        "type",
        "name",
        "protocol",
        "file",
        "line",
        "reason",
        "priority",
    },
    "pattern_hint": {"type", "message", "line", "priority"},
}
_CONTEXT_FIELDS = {"file", "line", "action"}
_CHECK_FIELDS = {"check", "level", "passed", "detail"}
_REPLY_SHAPES = {
    "suggestions": ({"suggestions", "context"}, {"total", "truncated"}),
    "gate": (
        {"protocol", "gate_level", "passed", "checks_passed", "checks_total", "checks"},
        {"skipped_files", "skipped_file_count", "warnings"},
    ),
}
# Row fields a row carries only sometimes: the include check's unresolved list.
_OPTIONAL_CHECK_FIELDS = {"unresolved"}

_NOT_READY_SENTENCE = (
    "An empty suggestions list with context: null means the requirement graph "
    "is not built yet or its build failed, so it proves nothing."
)


def _frame_file(root) -> str:
    """Write a protocol's ``*_frame.ivy`` under *root*; return its real path."""
    frame = root / "protocol-testing" / "minip" / "minip_stack" / "ping_frame.ivy"
    frame.parent.mkdir(parents=True)
    frame.write_text("#lang ivy1.7\n\naction send\naction recv\n")
    return str(frame.resolve())


def _graph_with_every_type(frame: str):
    """A graph whose suggestions on *frame* take every type the tool returns.

    ``recv`` (0-based line 9) is constrained by no requirement and ``count``
    (0-based line 4) is read by none; ``orphan`` is a state variable with no
    symbol, so no file and no line.
    """
    from ivy_lsp.core.analysis.requirement_graph import ActionNode, StateVarNode
    from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel

    graph = ScopedRequirementModel()
    graph.add_action(
        ActionNode(
            id="/recv",
            name="recv",
            qualified_name="minip.recv",
            file=frame,
            line=9,
            protocol="",
        )
    )
    for name, file, line in (("count", frame, 4), ("orphan", "", 0)):
        graph.add_state_var(
            StateVarNode(
                id=f"/{name}",
                name=name,
                qualified_name=f"minip.{name}",
                file=file,
                line=line,
                protocol="",
            )
        )
    return graph


async def _suggestions_on(root, args: dict) -> dict:
    """Call ivy_quality(suggestions) on *root* with ``_graph_with_every_type``."""
    from ivy_lsp.mcp.startup import start_mcp

    frame = _frame_file(root)
    mcp = start_mcp(
        workspace_root=str(root),
        requirement_graph=_graph_with_every_type(frame),
        _return_app=True,
    )
    args = {key: frame if value == "<frame>" else value for key, value in args.items()}
    result = await mcp.call_tool("ivy_quality", {"mode": "suggestions", **args})
    return json.loads(extract_text(result))


async def _quality_tool(tmp_path):
    mcp = get_mcp_app(workspace_root=str(tmp_path))
    tools = {tool.name: tool for tool in await mcp.list_tools()}
    return tools["ivy_quality"]


def _mode_line(description: str, mode: str) -> str:
    lines = [ln for ln in description.splitlines() if ln.startswith(f"- {mode}:")]
    assert len(lines) == 1, lines
    return lines[0]


def _mode_arrow(description: str, mode: str) -> str:
    # The reply shape alone: the prose before `->` names words such as "file".
    line = _mode_line(description, mode)
    assert line.count("->") == 1, line
    return line.split("->", 1)[1]


class TestReplyShapes:
    @pytest.mark.asyncio
    async def test_a_suggestions_reply_carries_exactly_the_tables_keys(self, tmp_path):
        data = await _suggestions_on(tmp_path, {"relative_path": "<frame>"})
        keys, _optional = _REPLY_SHAPES["suggestions"]

        assert set(data) - {"_context"} == keys
        assert set(data["context"]) == _CONTEXT_FIELDS
        types = {s["type"] for s in data["suggestions"]}
        assert types == set(_SUGGESTION_FIELDS)
        for suggestion in data["suggestions"]:
            assert set(suggestion) == _SUGGESTION_FIELDS[suggestion["type"]], suggestion

    @pytest.mark.asyncio
    async def test_a_gate_reply_carries_exactly_the_tables_keys(self, tmp_path):
        create_protocol_workspace(tmp_path)
        mcp = get_mcp_app(workspace_root=str(tmp_path))
        result = await mcp.call_tool(
            "ivy_quality",
            {"mode": "gate", "protocol": "minip", "gate_level": "comprehensive"},
        )
        data = json.loads(extract_text(result))
        keys, _optional = _REPLY_SHAPES["gate"]

        # Every reply also carries outcome, as the description says.
        assert set(data) - {"_context", "outcome"} == keys
        assert data["checks"]
        for check in data["checks"]:
            assert set(check) - _OPTIONAL_CHECK_FIELDS == _CHECK_FIELDS, check


class TestSuggestionLinesAreOneBased:
    @pytest.mark.asyncio
    async def test_a_files_suggestions_show_their_lines_from_one(self, tmp_path):
        data = await _suggestions_on(tmp_path, {"relative_path": "<frame>"})

        lines = {(s["type"], s.get("name"), s["line"]) for s in data["suggestions"]}
        assert lines == {
            ("uncovered_action", "recv", 10),
            ("unguarded_state", "count", 5),
            ("pattern_hint", None, 0),
        }

    @pytest.mark.asyncio
    async def test_a_suggestion_with_no_file_shows_line_zero(self, tmp_path):
        data = await _suggestions_on(tmp_path, {})

        lines = {(s["name"], s["line"]) for s in data["suggestions"]}
        assert lines == {("recv", 10), ("count", 5), ("orphan", 0)}


class TestDescriptionNamesTheReply:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", sorted(_REPLY_SHAPES))
    async def test_mode_line_names_every_key_and_row_field(self, tmp_path, mode):
        arrow = _mode_arrow((await _quality_tool(tmp_path)).description, mode)
        keys, optional = _REPLY_SHAPES[mode]
        names = keys | optional
        if mode == "suggestions":
            names |= _CONTEXT_FIELDS
            for fields in _SUGGESTION_FIELDS.values():
                names |= fields
        else:
            names |= _CHECK_FIELDS | _OPTIONAL_CHECK_FIELDS

        missing = sorted(n for n in names if not re.search(rf"\b{n}\b", arrow))
        assert missing == [], arrow

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("mode", "absent"),
        [
            ("suggestions", "severity"),
            ("suggestions", "category"),
            ("gate", "failures"),
        ],
    )
    async def test_mode_line_names_no_key_the_reply_lacks(self, tmp_path, mode, absent):
        line = _mode_line((await _quality_tool(tmp_path)).description, mode)
        assert not re.search(rf"\b{absent}\b", line), line

    @pytest.mark.asyncio
    async def test_the_description_names_each_type_each_priority_and_not_ready(
        self, tmp_path
    ):
        description = (await _quality_tool(tmp_path)).description
        prose = description.split("Args:", 1)[0]
        for mode in _REPLY_SHAPES:
            prose = prose.replace(_mode_line(description, mode), "")

        # Each type is named with its clause, in parentheses right after it.
        for kind in _SUGGESTION_FIELDS:
            assert re.search(rf"\b{kind} \(", prose), kind
        for priority in ("high", "medium", "low"):
            assert re.search(rf"\b{priority}\b", prose), priority
        assert _NOT_READY_SENTENCE in description

    @pytest.mark.asyncio
    async def test_the_tool_takes_no_context_argument(self, tmp_path):
        tool = await _quality_tool(tmp_path)
        assert "context" not in tool.inputSchema["properties"]
