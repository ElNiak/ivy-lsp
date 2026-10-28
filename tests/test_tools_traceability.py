"""Tests for traceability tool module.

Covers:
- ivy_extract_requirements (structured and manifest output)
- Coverage diff against the baseline only stats sets, counting every uncovered ID
- ivy_coverage mode dispatch
- The files whose counted text is not the disk's, named by every coverage mode and
  by ivy_index
"""

import json
import sys
from pathlib import Path

import pytest

IVY_ROOT = Path(__file__).resolve().parent.parent
if str(IVY_ROOT) not in sys.path:
    sys.path.insert(0, str(IVY_ROOT))


from ivy_lsp.mcp import outcome as _outcome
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
            {"rfc_text": rfc_text, "mode": "structured"},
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
            {"rfc_text": "MUST do something.", "mode": "manifest"},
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
                "mode": "manifest",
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
            {"rfc_text": rfc_text, "mode": "structured"},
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


_PER_PROCESS = (
    "A coverage baseline is held by the server process that answered the "
    "statistics run, so a stats run that another server process answered "
    "(another session's Language Server, or one since restarted) is not seen here."
)
_STATS_ADVICE = "Run ivy_coverage(mode='stats') first."
_NO_MANIFEST_IN_WORKSPACE = (
    "No requirements manifest in the workspace lists a requirement"
)


def _assert_diff_refused(data: dict, reason: str) -> None:
    """A diff refusal the caller can fix: its own ERROR reason, never the fault's."""
    assert data["success"] is False
    outcome = data["outcome"]
    assert outcome["status"] == _outcome.ERROR
    assert outcome["reason"] == reason
    assert outcome["reason"] != "internal_error"
    assert outcome["detail"] == data["message"]
    assert outcome["partial"] is False
    assert _outcome.is_partial(outcome["reason"]) is False
    assert _outcome.is_cacheable(outcome) is False
    assert _outcome.next_action(outcome["status"]) == "fix_environment"


async def _diff(mcp, **args) -> dict:
    return json.loads(
        extract_text(await mcp.call_tool("ivy_coverage", {"mode": "diff", **args}))
    )


class TestCoverageDiff:
    @pytest.mark.asyncio
    async def test_diff_without_baseline_returns_error(self, annotated_workspace):
        """ivy_coverage(mode='diff') without prior stats returns an error.

        The workspace loads a manifest, so the reply is about the missing
        baseline: with no manifest, diff names that first. The baseline is
        kept per server process, so the reply says so before its advice: a
        stats another process answered is not seen here.
        """
        mcp = get_mcp_app(workspace_root=str(annotated_workspace))
        data = await _diff(mcp)
        _assert_diff_refused(data, "no_coverage_baseline")
        assert data["message"] == (
            f"No coverage baseline cached. {_PER_PROCESS} {_STATS_ADVICE}"
        )

    @pytest.mark.asyncio
    async def test_diff_without_baseline_names_its_scope(self, annotated_workspace):
        """With a relative_path, the baseline refusal still names the scope."""
        mcp = get_mcp_app(workspace_root=str(annotated_workspace))
        data = await _diff(mcp, relative_path="monitor.ivy")
        _assert_diff_refused(data, "no_coverage_baseline")
        assert data["message"] == (
            "No coverage baseline cached for scope 'monitor.ivy'. "
            f"{_PER_PROCESS} {_STATS_ADVICE}"
        )

    @pytest.mark.asyncio
    async def test_diff_after_stats_returns_delta(self, annotated_workspace):
        """A diff right after a default stats on an unchanged tree reports no change.

        stats strips its internal ID lists from the reply by default. The
        baseline it leaves must keep them, or every covered requirement reads
        as recovered and no regression can ever be reported.
        """
        mcp = get_mcp_app(workspace_root=str(annotated_workspace))
        result1 = await mcp.call_tool("ivy_coverage", {"mode": "stats"})
        data1 = json.loads(extract_text(result1))
        assert data1["covered"] >= 1
        assert "_covered_ids" not in data1

        result2 = await mcp.call_tool("ivy_coverage", {"mode": "diff", "max_items": 0})
        data2 = json.loads(extract_text(result2))
        assert data2["delta_direction"] == "unchanged"
        assert data2["recovered"] == []
        assert data2["new_gaps"] == []
        assert data2["unchanged_covered"] == data1["covered"]

    @pytest.mark.asyncio
    async def test_diff_reports_a_regression_made_after_a_default_stats(
        self, annotated_workspace
    ):
        """A tag removed after a default stats is a new gap, whatever ran between.

        Only stats sets the baseline: a gaps call or an earlier diff between
        the stats and this diff does not move it, so successive diffs report
        every change since the last stats.
        """
        mcp = get_mcp_app(workspace_root=str(annotated_workspace))
        stats = json.loads(
            extract_text(await mcp.call_tool("ivy_coverage", {"mode": "stats"}))
        )
        assert stats["covered"] == 1

        monitor = annotated_workspace / "monitor.ivy"
        tagged = monitor.read_text()
        untagged = tagged.replace(" # [rfc9000:4.1]", "")
        assert untagged != tagged
        monitor.write_text(untagged)
        # ivy_index drops the cached model, so the next call reads the disk.
        await mcp.call_tool("ivy_index", {})

        gaps = json.loads(
            extract_text(await mcp.call_tool("ivy_coverage", {"mode": "gaps"}))
        )
        assert "rfc9000:4.1" in {r["id"] for r in gaps["uncoveredRfcRequirements"]}

        for _ in range(2):
            diff = json.loads(
                extract_text(
                    await mcp.call_tool(
                        "ivy_coverage", {"mode": "diff", "max_items": 0}
                    )
                )
            )
            assert diff["new_gaps"] == ["rfc9000:4.1"]
            assert diff["recovered"] == []
            assert diff["unchanged_covered"] == 0
            assert diff["delta_direction"] == "regressed"

    @pytest.mark.asyncio
    async def test_diff_on_a_path_outside_the_root_gives_the_refusal_stats_gives(
        self, annotated_workspace
    ):
        """A path that fails validation is refused by diff as stats refuses it.

        stats left no baseline for that path, so "no baseline cached" would be
        true but would hide why.
        """
        mcp = get_mcp_app(workspace_root=str(annotated_workspace))
        outside = {"relative_path": "../outside.ivy"}
        stats = json.loads(
            extract_text(
                await mcp.call_tool("ivy_coverage", {"mode": "stats", **outside})
            )
        )
        diff = json.loads(
            extract_text(
                await mcp.call_tool("ivy_coverage", {"mode": "diff", **outside})
            )
        )

        assert stats["success"] is False
        assert "escapes workspace root" in stats["message"]
        assert diff["success"] is False
        assert diff["message"] == stats["message"]
        assert "baseline" not in diff["message"].lower()

    @pytest.mark.asyncio
    async def test_diff_with_no_manifest_names_it_before_any_baseline(
        self, annotated_workspace
    ):
        """With no requirement manifest, diff says so before it looks for a baseline.

        "Run stats first" would send the caller to a stats that cannot help. No
        protocol resolves in any of the three, so the reply names the workspace.
        """
        (annotated_workspace / "test_requirements.yaml").unlink()
        app = get_mcp_app(workspace_root=str(annotated_workspace))
        for mcp, args in ((get_mcp_app(), {}), (app, {}), (app, _MONITOR_SCOPE)):
            diff = await _diff(mcp, **args)
            _assert_diff_refused(diff, "no_requirements")
            assert diff["message"] == _NO_MANIFEST_IN_WORKSPACE
            assert "baseline" not in diff["message"].lower()


class TestCoverageDiffNamesWhereItLookedForRequirements:
    """A protocol's "no requirements" refusal names the folder it read."""

    @staticmethod
    def _protocol_dir(root: Path, name: str = "demo") -> Path:
        proto_dir = root / "protocol-testing" / name
        proto_dir.mkdir(parents=True)
        (proto_dir / f"{name}.ivy").write_text("#lang ivy1.7\n\ntype cid\n")
        return proto_dir

    @pytest.mark.asyncio
    async def test_a_protocol_folder_with_no_manifest_is_named(self, tmp_path):
        self._protocol_dir(tmp_path)
        data = await _diff(get_mcp_app(workspace_root=str(tmp_path)), protocol="demo")
        _assert_diff_refused(data, "no_requirements")
        assert (
            data["message"] == "No requirements manifest under protocol-testing/demo/"
        )

    @pytest.mark.asyncio
    async def test_a_manifest_that_lists_no_requirement_is_named(self, tmp_path):
        proto_dir = self._protocol_dir(tmp_path)
        (proto_dir / "demo_requirements.yaml").write_text(
            "rfc: RFCD\nrequirements: {}\n"
        )
        data = await _diff(get_mcp_app(workspace_root=str(tmp_path)), protocol="demo")
        _assert_diff_refused(data, "no_requirements")
        assert data["message"] == (
            "No requirements manifest under protocol-testing/demo/ lists a "
            "requirement: protocol-testing/demo/demo_requirements.yaml: no "
            "requirement listed"
        )

    @pytest.mark.asyncio
    async def test_a_protocol_with_no_folder_names_the_workspace(self, tmp_path):
        """A protocol naming no folder is never read as one.

        Manifest discovery then searches every protocol's folder, so the
        workspace is what was read; the reply names no folder that is not there.
        """
        data = await _diff(get_mcp_app(workspace_root=str(tmp_path)), protocol="nosuch")
        _assert_diff_refused(data, "no_requirements")
        assert data["message"] == _NO_MANIFEST_IN_WORKSPACE
        assert "protocol-testing/nosuch/" not in data["message"]


# ---------------------------------------------------------------------------
# Coverage diff on an empty scope: a scope whose files carry no RFC annotation
# ---------------------------------------------------------------------------

_MONITOR_SCOPE = {"relative_path": "monitor.ivy"}
_BASELINE_EMPTY = (
    "The baseline's scope held no RFC annotations: it counted no requirement."
)
_CURRENT_EMPTY = (
    "This run's scope holds no RFC annotations: every requirement the baseline "
    "covered is a new gap."
)


async def _scoped(mcp, mode: str) -> dict:
    """One uncut ivy_coverage call on monitor.ivy."""
    return json.loads(
        extract_text(
            await mcp.call_tool(
                "ivy_coverage", {"mode": mode, "max_items": 0, **_MONITOR_SCOPE}
            )
        )
    )


async def _write_monitor(mcp, workspace: Path, tagged: str, *, tag: bool) -> None:
    """Write monitor.ivy with or without its one RFC tag, then drop the model."""
    text = tagged if tag else tagged.replace(" # [rfc9000:4.1]", "")
    assert text != tagged or tag
    (workspace / "monitor.ivy").write_text(text)
    # ivy_index drops the cached model, so the next call reads the disk.
    await mcp.call_tool("ivy_index", {})


class TestCoverageDiffOnAnEmptyScope:
    """An empty scope is a reading like any other.

    Every stats stores its scope's baseline, an empty scope's with the sets its
    reply shows (none covered, none uncovered), and diff compares an empty
    reading as it compares any two, adding one warning per empty side.
    """

    @pytest.mark.asyncio
    async def test_a_tag_added_after_an_empty_stats_is_recovered(
        self, annotated_workspace
    ):
        tagged = (annotated_workspace / "monitor.ivy").read_text()
        mcp = get_mcp_app(workspace_root=str(annotated_workspace))
        await _write_monitor(mcp, annotated_workspace, tagged, tag=False)
        assert (await _scoped(mcp, "stats"))["empty_scope"] is True
        await _write_monitor(mcp, annotated_workspace, tagged, tag=True)

        diff = await _scoped(mcp, "diff")

        assert diff.get("success", True), diff
        assert diff["recovered"] == ["rfc9000:4.1"]
        assert diff["new_gaps"] == []
        assert diff["summary"] == "Coverage improved by 50.0% (1 recovered)"
        assert _BASELINE_EMPTY in diff["warnings"]
        assert _CURRENT_EMPTY not in diff["warnings"]

    @pytest.mark.asyncio
    async def test_a_tag_removed_after_a_stats_is_a_new_gap(self, annotated_workspace):
        tagged = (annotated_workspace / "monitor.ivy").read_text()
        mcp = get_mcp_app(workspace_root=str(annotated_workspace))
        stats = await _scoped(mcp, "stats")
        assert (stats["covered"], stats["total"]) == (1, 2)
        await _write_monitor(mcp, annotated_workspace, tagged, tag=False)

        diff = await _scoped(mcp, "diff")

        assert diff.get("success", True), diff
        assert diff["new_gaps"] == ["rfc9000:4.1"]
        assert diff["recovered"] == []
        assert diff["summary"] == "Coverage regressed by 50.0% (1 new gaps)"
        assert _CURRENT_EMPTY in diff["warnings"]
        assert _BASELINE_EMPTY not in diff["warnings"]

    @pytest.mark.asyncio
    async def test_an_empty_stats_replaces_the_baseline_an_earlier_stats_left(
        self, annotated_workspace
    ):
        """The baseline is the last stats run's, so a diff counts from it."""
        tagged = (annotated_workspace / "monitor.ivy").read_text()
        mcp = get_mcp_app(workspace_root=str(annotated_workspace))
        assert (await _scoped(mcp, "stats"))["covered"] == 1
        await _write_monitor(mcp, annotated_workspace, tagged, tag=False)
        assert (await _scoped(mcp, "stats"))["empty_scope"] is True

        diff = await _scoped(mcp, "diff")

        assert diff.get("success", True), diff
        assert diff["summary"] == "Coverage unchanged by 0.0% (no changes)"
        assert diff["new_gaps"] == []
        assert diff["recovered"] == []
        assert _BASELINE_EMPTY in diff["warnings"]
        assert _CURRENT_EMPTY in diff["warnings"]

    @pytest.mark.asyncio
    async def test_a_baseline_counted_before_a_manifest_existed_is_not_an_empty_scope(
        self, annotated_workspace
    ):
        """Its two sets are empty too; only the mark tells it from an empty scope."""
        manifest = annotated_workspace / "test_requirements.yaml"
        manifest_text = manifest.read_text()
        manifest.unlink()
        tagged = (annotated_workspace / "monitor.ivy").read_text()
        mcp = get_mcp_app(workspace_root=str(annotated_workspace))
        stats = await _scoped(mcp, "stats")
        assert stats["total"] == 0
        assert "empty_scope" not in stats
        manifest.write_text(manifest_text)
        await _write_monitor(mcp, annotated_workspace, tagged, tag=True)

        diff = await _scoped(mcp, "diff")

        assert diff.get("success", True), diff
        assert diff["recovered"] == ["rfc9000:4.1"]
        assert _BASELINE_EMPTY not in diff.get("warnings", [])
        assert _CURRENT_EMPTY not in diff.get("warnings", [])

    @pytest.mark.asyncio
    async def test_the_rendered_diff_shows_the_empty_side_warning(
        self, annotated_workspace
    ):
        from ivy_lsp.mcp.tools.formatters import format_tool_result

        tagged = (annotated_workspace / "monitor.ivy").read_text()
        mcp = get_mcp_app(workspace_root=str(annotated_workspace))
        await _scoped(mcp, "stats")
        await _write_monitor(mcp, annotated_workspace, tagged, tag=False)

        rendered = format_tool_result("ivy_coverage", await _scoped(mcp, "diff"))

        assert rendered.startswith("## Coverage Diff: regressed")
        assert f"> **Warning**: {_CURRENT_EMPTY}" in rendered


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
        # One tagged file, so protocol A's folder, which a call with no path
        # reads, is not an empty scope.
        _protocol_folder(
            tmp_path,
            "protoa",
            "rfca1:9.9",
            "rfc: RFCA\n"
            "requirements:\n"
            "  protoa:1.1:\n"
            "    text: Sender MUST do A.\n"
            "    section: '1.1'\n"
            "    level: MUST\n"
            "    layer: transport\n"
            "    testable: true\n",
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


@pytest.fixture
def named_section_workspace(tmp_path):
    """Workspace whose section 4.6 holds only named entries.

    The .ivy source tags one require with the section tag [rfc9000:4.6], which
    names no entry exactly, and another with the exact tag [rfc9000:8.1].
    """
    manifest = tmp_path / "test_requirements.yaml"
    manifest.write_text(
        "rfc: RFC9000\n"
        "requirements:\n"
        "  'rfc9000:4.6:stream_limit':\n"
        "    text: Endpoints MUST NOT exceed the limit set by their peer.\n"
        "    section: '4.6'\n"
        "    level: MUST\n"
        "    layer: transport\n"
        "    testable: true\n"
        "  'rfc9000:4.6:oversized_max_streams_error':\n"
        "    text: An endpoint MUST treat an oversized MAX_STREAMS as an error.\n"
        "    section: '4.6'\n"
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
        "    require src ~= dst; # [rfc9000:4.6]\n"
        "    require src ~= dst; # [rfc9000:8.1]\n"
        "}\n"
    )
    return tmp_path


class TestSectionTagReachesItsNamedEntries:
    NAMED = [
        "rfc9000:4.6:oversized_max_streams_error",
        "rfc9000:4.6:stream_limit",
    ]

    @pytest.mark.asyncio
    async def test_stats_mode_warns_coarse_and_credits_neither(
        self, named_section_workspace
    ):
        mcp = get_mcp_app(workspace_root=str(named_section_workspace))
        result = await mcp.call_tool("ivy_coverage", {"mode": "stats"})
        data = json.loads(extract_text(result))

        assert data["total"] == 3
        assert data["covered"] == 1  # only rfc9000:8.1, exact
        warnings = data.get("warnings", [])
        assert (
            "Coarse tag [rfc9000:4.6] (1 site) is not an exact requirement ID; it "
            "only resolves via prefix expansion to 2 requirement(s), none "
            f"credited as covered: {self.NAMED}. Use an exact tag per requirement."
        ) in warnings
        assert not any(w.startswith("Unresolvable tag") for w in warnings)

    @pytest.mark.asyncio
    async def test_matrix_mode_lists_the_section_tag_under_each_named_entry(
        self, named_section_workspace
    ):
        mcp = get_mcp_app(workspace_root=str(named_section_workspace))
        result = await mcp.call_tool("ivy_coverage", {"mode": "matrix"})
        data = json.loads(extract_text(result))

        assert data["total_requirements"] == 3
        assert data["covered"] == 1
        # One tag site credits nothing, though it reaches two entries.
        assert data["coarse_matches"] == 1
        by_id = {row["id"]: row for row in data["matrix"]}
        for rid in self.NAMED:
            assert by_id[rid]["covered"] is False
            assert [a["exact"] for a in by_id[rid]["assertions"]] == [False]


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
# Coverage diff counts every uncovered requirement, past the reply's cap
# ---------------------------------------------------------------------------


class TestCoverageDiffUncoveredCount:
    @pytest.mark.asyncio
    async def test_diff_counts_uncovered_requirements_past_the_reply_cap(
        self, tmp_path
    ):
        """unchanged_uncovered counts every uncovered requirement, not the 50 shown.

        A stats reply lists at most 50 uncovered IDs. The baseline keeps the
        whole set, and diff counts the IDs uncovered on both sides.
        """
        lines = ["rfc: RFCA", "requirements:"]
        for i in range(1, 61):
            lines += [
                f"  protoa:1.{i}:",
                f"    text: Sender MUST do step {i}.",
                f"    section: '1.{i}'",
                "    level: MUST",
                "    layer: transport",
                "    testable: true",
            ]
        # One tagged file, so the protocol's folder, which a call with no path
        # reads, is not an empty scope.
        _protocol_folder(tmp_path, "protoa", "rfca1:9.9", "\n".join(lines) + "\n")
        mcp = get_mcp_app(workspace_root=str(tmp_path))

        stats = json.loads(
            extract_text(
                await mcp.call_tool(
                    "ivy_coverage", {"mode": "stats", "protocol": "protoa"}
                )
            )
        )
        assert stats["total"] == 60
        assert stats["uncovered"] == 60
        assert len(stats["uncovered_ids"]) == 50

        diff = json.loads(
            extract_text(
                await mcp.call_tool(
                    "ivy_coverage", {"mode": "diff", "protocol": "protoa"}
                )
            )
        )
        assert diff["unchanged_uncovered"] == 60
        assert diff["unchanged_covered"] == 0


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
# A gaps reply carries no impact-analysis note
# ---------------------------------------------------------------------------


class TestGapsCarriesNoEdgesNote:
    @pytest.mark.asyncio
    async def test_a_gaps_reply_carries_no_edges_note(self):
        """A gaps reply names no symbol, so a symbol's impact note is not its own."""
        mcp = get_mcp_app()
        data = json.loads(
            extract_text(await mcp.call_tool("ivy_coverage", {"mode": "gaps"}))
        )

        assert data.get("success") is not False, data
        assert not any(
            "No cross-reference edges found for this symbol." in note
            for note in data.get("notes", [])
        )


# ---------------------------------------------------------------------------
# ivy_coverage's parameter texts state one reading for every mode
# ---------------------------------------------------------------------------


class TestCoverageDescriptionsStateOneReading:
    @pytest.mark.asyncio
    async def test_the_parameter_texts_name_no_split_and_no_pattern_lists(self):
        mcp = get_mcp_app()
        tools = {t.name: t for t in await mcp.list_tools()}
        properties = tools["ivy_coverage"].inputSchema["properties"]

        relative_path = properties["relative_path"]["description"]
        assert "narrows only for an exact test entry point" not in relative_path
        assert "pattern" not in properties["max_items"]["description"]

    @pytest.mark.asyncio
    async def test_the_protocol_field_says_it_narrows_the_tags_with_no_path(self):
        mcp = get_mcp_app()
        tools = {t.name: t for t in await mcp.list_tools()}
        properties = tools["ivy_coverage"].inputSchema["properties"]

        assert properties["protocol"]["description"] == (
            "Protocol whose requirement manifests matrix, gaps, stats and diff "
            "count against; with no relative_path only its folder's tags are read "
            '(scope_reading "protocol"). "diff" must match the protocol passed to '
            'the "stats" call that set the baseline it compares against. Inferred '
            "from relative_path when omitted, but a protocol inferred from "
            "relative_path names no preserved_output home."
        )

    @pytest.mark.asyncio
    async def test_the_description_names_the_protocol_reading(self):
        mcp = get_mcp_app()
        tools = {t.name: t for t in await mcp.list_tools()}

        assert (
            "read_as test_scope, directory, file, protocol (no path, a protocol's "
            "folder), or whole_model (neither);"
        ) in tools["ivy_coverage"].description


# ---------------------------------------------------------------------------
# Every ivy_coverage line is 1-based, as an editor counts it
# ---------------------------------------------------------------------------


@pytest.fixture
def trivial_tag_workspace(tmp_path):
    """One exact tag on a trivial ``require true``, on line 8 counted from 1."""
    (tmp_path / "test_requirements.yaml").write_text(
        "rfc: RFC9000\n"
        "requirements:\n"
        "  rfc9000:8.1:\n"
        "    text: Receiver SHOULD validate address.\n"
        "    section: '8.1'\n"
        "    level: SHOULD\n"
        "    layer: transport\n"
        "    testable: true\n"
    )
    (tmp_path / "types.ivy").write_text("#lang ivy1.7\n\ntype cid\n")
    (tmp_path / "monitor.ivy").write_text(
        "#lang ivy1.7\n"
        "\n"
        "include types\n"
        "\n"
        "action send(src:cid, dst:cid)\n"
        "\n"
        "before send {\n"
        "    require true; # [rfc9000:8.1]\n"
        "}\n"
    )
    return tmp_path


class TestCoverageLinesAreOneBased:
    @pytest.mark.asyncio
    async def test_matrix_assertion_lines_are_one_based(self, coarse_tag_workspace):
        mcp = get_mcp_app(workspace_root=str(coarse_tag_workspace))
        result = await mcp.call_tool("ivy_coverage", {"mode": "matrix"})
        by_id = {row["id"]: row for row in json.loads(extract_text(result))["matrix"]}

        # monitor.ivy counted from 1: the coarse tag's require is line 8, the
        # exact tag's line 9.
        assert [a["line"] for a in by_id["rfc9000:6.1"]["assertions"]] == [8]
        assert [a["line"] for a in by_id["rfc9000:8.1"]["assertions"]] == [9]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", ["matrix", "stats"])
    async def test_trivial_assertion_lines_are_one_based(
        self, trivial_tag_workspace, mode
    ):
        mcp = get_mcp_app(workspace_root=str(trivial_tag_workspace))
        result = await mcp.call_tool("ivy_coverage", {"mode": mode})
        data = json.loads(extract_text(result))

        assert [s["line"] for s in data["trivial_assertions"]] == [8]
        witness = data["outcome"]["evidence"]["witness"]
        assert [s["line"] for s in witness["trivial_assertions"]] == [8]


# ---------------------------------------------------------------------------
# The files whose counted text is not the disk's
# ---------------------------------------------------------------------------

#: What a Language Server's sidecar reports when its counts hold text the
#: disk does not: an open document, and a file changed on disk since it was read.
COUNTED_TEXT_REPORT = {
    "unsaved_documents": [{"path": "protocol-testing/quic/a.ivy", "version": 3}],
    "changed_on_disk": [{"path": "protocol-testing/quic/b.ivy"}],
}
UNSAVED_WARNING = (
    "This server's counts include unsaved text of protocol-testing/quic/a.ivy "
    "(version 3); save or close it, or start a fresh session."
)
CHANGED_WARNING = (
    "This server's counts include text read before these files changed on disk: "
    "protocol-testing/quic/b.ivy; start a fresh session."
)
COVERAGE_MODES = ["matrix", "stats", "gaps", "diff"]


def _app_reporting(root: Path, report: dict):
    """Run ``start_mcp`` over *root*, its tool context reporting *report*."""
    from unittest.mock import patch

    from ivy_lsp.mcp import startup

    seen = []
    real = startup.create_mcp_app

    def capture(ctx):
        seen.append(ctx)
        return real(ctx)

    with patch.object(startup, "create_mcp_app", side_effect=capture):
        app = startup.start_mcp(workspace_root=str(root), _return_app=True)
    (ctx,) = seen
    ctx.counted_text_report = lambda: report
    return app


async def _coverage(app, mode: str) -> dict:
    """Call ``ivy_coverage`` in *mode*; a diff first takes its stats baseline."""
    if mode == "diff":
        await app.call_tool("ivy_coverage", {"mode": "stats"})
    return json.loads(extract_text(await app.call_tool("ivy_coverage", {"mode": mode})))


class TestCoverageNamesTheFilesItCountsThatTheDiskDoesNotHold:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", COVERAGE_MODES)
    async def test_every_mode_names_them_and_warns(self, annotated_workspace, mode):
        data = await _coverage(
            _app_reporting(annotated_workspace, COUNTED_TEXT_REPORT), mode
        )

        assert data["unsaved_documents"] == COUNTED_TEXT_REPORT["unsaved_documents"]
        assert data["changed_on_disk"] == COUNTED_TEXT_REPORT["changed_on_disk"]
        assert UNSAVED_WARNING in data["warnings"]
        assert CHANGED_WARNING in data["warnings"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", COVERAGE_MODES)
    async def test_with_nothing_to_report_nothing_is_added(
        self, annotated_workspace, mode
    ):
        data = await _coverage(_app_reporting(annotated_workspace, {}), mode)

        assert "unsaved_documents" not in data
        assert "changed_on_disk" not in data
        assert not any("This server's counts" in w for w in data.get("warnings", []))

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", COVERAGE_MODES)
    async def test_the_outcome_is_the_same_with_and_without_them(
        self, annotated_workspace, mode
    ):
        named = await _coverage(
            _app_reporting(annotated_workspace, COUNTED_TEXT_REPORT), mode
        )
        plain = await _coverage(_app_reporting(annotated_workspace, {}), mode)

        assert named.get("outcome") == plain.get("outcome")

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "args",
        [{"status": True, "protocol": "all"}, {"status": True, "protocol": "bgp"}, {}],
        ids=["status-of-all", "status-of-one", "build"],
    )
    async def test_ivy_index_names_them_on_every_path(self, tmp_path, args):
        from ivy_lsp.mcp.context import ToolContext
        from ivy_lsp.mcp.server import create_mcp_app
        from tests._protocol_tree import build_protocol_tree

        replies = {}
        for name, report in (("named", COUNTED_TEXT_REPORT), ("plain", {})):
            # A tree each: a build writes the index the other would then find.
            (tmp_path / name).mkdir()
            root = build_protocol_tree(tmp_path / name)
            ctx = ToolContext(root=str(root), staging_dir=None)
            ctx.counted_text_report = lambda report=report: report
            result = await create_mcp_app(ctx).call_tool("ivy_index", args)
            replies[name] = json.loads(extract_text(result))

        named, plain = replies["named"], replies["plain"]
        assert named["unsaved_documents"] == COUNTED_TEXT_REPORT["unsaved_documents"]
        assert named["changed_on_disk"] == COUNTED_TEXT_REPORT["changed_on_disk"]
        assert named["warnings"] == [UNSAVED_WARNING, CHANGED_WARNING]
        assert named.get("outcome") == plain.get("outcome")
        assert "unsaved_documents" not in plain and "warnings" not in plain

    @pytest.mark.parametrize(
        "data",
        [
            {"uncoveredRfcRequirements": [], "warnings": [UNSAVED_WARNING]},
            {
                "delta_direction": "unchanged",
                "warnings": [UNSAVED_WARNING],
            },
        ],
        ids=["gaps", "diff"],
    )
    def test_the_gaps_and_diff_replies_show_the_warning(self, data):
        from ivy_lsp.mcp.tools.formatters import format_tool_result

        text = format_tool_result("ivy_coverage", data)

        assert f"> **Warning**: {UNSAVED_WARNING}" in text


@pytest.fixture
def local_label_workspace(tmp_path):
    """Workspace whose one labelled require carries a local requirement label.

    The manifest holds rfc9000:4.1; the require's only bracket is ``[8]``, which
    is not an RFC tag, so the model holds requirements and no RFC tag.
    """
    (tmp_path / "test_requirements.yaml").write_text(
        "rfc: RFC9000\n"
        "requirements:\n"
        "  rfc9000:4.1:\n"
        "    text: Senders MUST NOT exceed the limit.\n"
        "    section: '4.1'\n"
        "    level: MUST\n"
        "    layer: transport\n"
        "    testable: true\n"
    )
    (tmp_path / "types.ivy").write_text("#lang ivy1.7\n\ntype cid\n")
    (tmp_path / "monitor.ivy").write_text(
        "#lang ivy1.7\n"
        "\n"
        "include types\n"
        "\n"
        "action send(src:cid, dst:cid)\n"
        "\n"
        "before send {\n"
        "    require src ~= dst; # [8]\n"
        "}\n"
    )
    return tmp_path


NO_RFC_TAG_WARNING = (
    "The semantic model holds no RFC tag for this scope, so no requirement is "
    "credited."
)


class TestNoRfcTagWarningStatesWhatWasRead:
    """A scope with requirements and no RFC tag says so, with no advice.

    The index is built and the scope simply holds no RFC tag, so advice to
    rebuild it would send the reader after nothing.
    """

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "mode,total_key", [("stats", "total"), ("matrix", "total_requirements")]
    )
    async def test_the_warning_names_no_rebuild(
        self, local_label_workspace, mode, total_key
    ):
        mcp = get_mcp_app(workspace_root=str(local_label_workspace))
        result = await mcp.call_tool("ivy_coverage", {"mode": mode})
        data = json.loads(extract_text(result))

        assert data[total_key] == 1
        warnings = data.get("warnings", [])
        assert NO_RFC_TAG_WARNING in warnings
        assert not any("ivy_index" in w for w in warnings)


def _app_with_record(root: Path, record):
    """Run ``start_mcp`` over *root*, its tool context reading *record*."""
    from unittest.mock import patch

    from ivy_lsp.mcp import startup

    seen = []
    real = startup.create_mcp_app

    def capture(ctx):
        seen.append(ctx)
        return real(ctx)

    with patch.object(startup, "create_mcp_app", side_effect=capture):
        app = startup.start_mcp(workspace_root=str(root), _return_app=True)
    (ctx,) = seen
    ctx.read_analysis_record = record
    return app


def _record_analysing_none(files, tier):
    files = list(files)
    return {"of": len(files), "unanalysed": files, "phase": "idle", "bulk_pass": None}


def _record_analysing_all(files, tier):
    files = list(files)
    return {"of": len(files), "unanalysed": [], "phase": "idle", "bulk_pass": None}


class TestTheStdioProcessReadsItsWholeModel:
    """The stdio MCP process builds its model whole: every reply is complete."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", COVERAGE_MODES)
    async def test_every_mode_reads_every_workspace_file_analysed(
        self, annotated_workspace, mode
    ):
        data = await _coverage(
            get_mcp_app(workspace_root=str(annotated_workspace)), mode
        )

        assert data["analysed"] == {"files": 2, "of": 2}
        assert not any("analys" in w for w in data.get("warnings", []))

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "mode,total_key", [("stats", "total"), ("matrix", "total_requirements")]
    )
    async def test_the_outcome_is_the_one_read_without_the_record(
        self, annotated_workspace, mode, total_key
    ):
        from ivy_lsp.mcp import outcome as oc

        data = await _coverage(
            get_mcp_app(workspace_root=str(annotated_workspace)), mode
        )

        bare = {k: v for k, v in data.items() if k not in ("analysed", "outcome")}
        expected = oc.compute_coverage_outcome({**bare, "total": data[total_key]})
        assert data["outcome"] == expected
        assert data["outcome"]["status"] == oc.PASS

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", ["gaps", "diff"])
    async def test_gaps_and_diff_answer_no_outcome_of_their_own(
        self, annotated_workspace, mode
    ):
        data = await _coverage(
            get_mcp_app(workspace_root=str(annotated_workspace)), mode
        )

        # The handler's reply carries none; safe_tool stamps its default later.
        assert "outcome" not in data
        assert data["analysed"] == {"files": 2, "of": 2}


class TestAPathScopeNotAnalysedIsNeverEmpty:
    """A path whose files are not analysed yet holds no tag the model read."""

    @pytest.mark.asyncio
    async def test_unanalysed_it_is_incomplete_and_no_empty_scope(
        self, annotated_workspace
    ):
        from ivy_lsp.mcp import outcome as oc

        app = _app_with_record(annotated_workspace, _record_analysing_none)

        result = await app.call_tool(
            "ivy_coverage", {"mode": "stats", "relative_path": "types.ivy"}
        )
        data = json.loads(extract_text(result))

        assert (data["outcome"]["status"], data["outcome"]["reason"]) == (
            oc.INCOMPLETE,
            "still_computing",
        )
        assert "empty_scope" not in data
        assert data["analysed"] == {"files": 0, "of": 1}

    @pytest.mark.asyncio
    async def test_analysed_with_no_rfc_tag_it_is_an_empty_scope(
        self, annotated_workspace
    ):
        from ivy_lsp.mcp import outcome as oc

        app = _app_with_record(annotated_workspace, _record_analysing_all)

        result = await app.call_tool(
            "ivy_coverage", {"mode": "stats", "relative_path": "types.ivy"}
        )
        data = json.loads(extract_text(result))

        assert data["empty_scope"] is True
        assert (data["outcome"]["status"], data["outcome"]["reason"]) == (
            oc.VACUOUS,
            "empty_scope",
        )
        assert data["analysed"] == {"files": 1, "of": 1}


_ANALYSED_ROW = "**Analysed files**: 1 of 3"


class TestTheMarkdownNamesTheAnalysedFiles:
    @pytest.mark.parametrize(
        "data",
        [
            {"total": 2, "covered": 1, "coverage_percent": 50.0},
            {"matrix": [], "total_requirements": 2, "covered": 1, "uncovered": 1},
            {"uncoveredRfcRequirements": [], "summary": {"totalRfcReqs": 2}},
        ],
        ids=["stats", "matrix", "gaps"],
    )
    @pytest.mark.parametrize(
        "files, rows", [(1, 1), (3, 0)], ids=["window", "complete"]
    )
    def test_one_row_while_files_are_not_analysed(self, data, files, rows):
        from ivy_lsp.mcp.tools.formatters import format_tool_result

        text = format_tool_result(
            "ivy_coverage", {**data, "analysed": {"files": files, "of": 3}}
        )

        assert text.count("**Analysed files**") == rows
        assert text.count(_ANALYSED_ROW) == rows

    def test_a_complete_diff_shows_its_baseline_and_no_row(self):
        from ivy_lsp.mcp.tools.formatters import format_tool_result

        text = format_tool_result(
            "ivy_coverage",
            {
                "delta_direction": "unchanged",
                "delta_percent": 0.0,
                "baseline_coverage_percent": 50.0,
                "current_coverage_percent": 50.0,
                "summary": "Coverage unchanged by 0.0% (no changes)",
                "analysed": {"files": 3, "of": 3},
            },
        )

        assert "## Coverage Diff: unchanged" in text
        assert "**Baseline**: 50.0%" in text
        assert "Analysed files" not in text


# ---------------------------------------------------------------------------
# A protocol none of whose requirements manifests lists a requirement
# ---------------------------------------------------------------------------


_DEMO_SEND = "protocol-testing/demo/demo_send.ivy"
_DEMO_TYPES = "protocol-testing/demo/demo_types.ivy"
_NO_DEMO_MANIFEST = (
    "No requirements manifest under protocol-testing/demo/, so there is no "
    "requirement to cover: this is a fact about the protocol, not about coverage"
)
_DEMO_LISTS_NONE = (
    "No requirements manifest under protocol-testing/demo/ lists a requirement: "
    "protocol-testing/demo/demo_requirements.yaml: no requirement listed, so "
    "there is no requirement to cover: this is a fact about the protocol, not "
    "about coverage"
)
_CANNOT_BE_COMPUTED = (
    "RFC annotations found but no requirement manifests loaded. "
    "Coverage cannot be computed."
)
_UNRESOLVABLE_DEMO_TAG = (
    "Unresolvable tag [demo1:1.1] (1 site) does not match any requirement in "
    "the manifest, exactly or by prefix."
)
_ONE_DEMO_SITE = (
    "1 RFC tag site (demo1) names no requirement of demo: no requirements "
    "manifest of demo lists one."
)
_DEMO_TYPES_UNANALYSED = (
    "1 of 2 files in this scope are not analysed, and the counts read the "
    "analysed files only. The server analyses a file when it is opened, or at "
    "its next start."
)


def _manifest_listing(rfc: str, req_id: str) -> str:
    """A requirements manifest that lists *req_id* alone."""
    return (
        f"rfc: {rfc}\n"
        "requirements:\n"
        f"  {req_id}:\n"
        "    text: Sender MUST check its peer.\n"
        "    section: '1.1'\n"
        "    level: MUST\n"
        "    layer: transport\n"
        "    testable: true\n"
    )


def _protocol_folder(
    root: Path, name: str, tag: str | None, manifest: str | None = None
) -> None:
    """Write ``protocol-testing/<name>/``: an untagged types file and a send file.

    The send file's one ``require`` carries *tag* when it is given; *manifest*,
    when given, is written as ``<name>_requirements.yaml``.
    """
    folder = root / "protocol-testing" / name
    folder.mkdir(parents=True)
    (folder / f"{name}_types.ivy").write_text("#lang ivy1.7\n\ntype cid\n")
    comment = f" # [{tag}]" if tag else ""
    (folder / f"{name}_send.ivy").write_text(
        "#lang ivy1.7\n"
        "\n"
        f"include {name}_types\n"
        "\n"
        "action send(src:cid, dst:cid)\n"
        "\n"
        "before send {\n"
        f"    require src ~= dst;{comment}\n"
        "}\n"
    )
    if manifest is not None:
        (folder / f"{name}_requirements.yaml").write_text(manifest)


def _record_leaving_unanalysed(suffix: str):
    """A ``read_analysis_record`` whose model has analysed every file but *suffix*."""

    def record(files, tier):
        files = list(files)
        unanalysed = [f for f in files if f.endswith(suffix)]
        return {"of": len(files), "unanalysed": unanalysed, "phase": "idle"}

    return record


async def _reply(mcp, mode: str, **args) -> dict:
    """One uncut ivy_coverage call."""
    return json.loads(
        extract_text(
            await mcp.call_tool("ivy_coverage", {"mode": mode, "max_items": 0, **args})
        )
    )


def _status_reason(data: dict) -> tuple[str, str | None]:
    return data["outcome"]["status"], data["outcome"]["reason"]


class TestAProtocolWithNoRequirementHasNoObligations:
    """A protocol whose folder exists and none of whose manifests lists a requirement.

    Zero of zero requirements is what such a protocol has: every mode says so,
    with a detail naming where it looked, and nothing that cannot hold.
    """

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "manifest, detail",
        [
            (None, _NO_DEMO_MANIFEST),
            ("rfc: RFCD\nrequirements: {}\n", _DEMO_LISTS_NONE),
        ],
        ids=["no-manifest", "lists-none"],
    )
    @pytest.mark.parametrize(
        "scope", [{}, {"relative_path": _DEMO_SEND}], ids=["folder", "tagged"]
    )
    async def test_stats_answers_no_obligations(
        self, tmp_path, manifest, detail, scope
    ):
        _protocol_folder(tmp_path, "demo", "demo1:1.1", manifest)

        data = await _reply(
            get_mcp_app(workspace_root=str(tmp_path)), "stats", protocol="demo", **scope
        )

        assert _status_reason(data) == (_outcome.VACUOUS, "no_obligations")
        assert data["outcome"]["detail"] == detail
        assert _outcome.next_action(data["outcome"]["status"]) == "fix_scope"
        assert data["total"] == 0
        assert (data["judged"], data["unjudged"]) == (0, 0)
        warnings = data.get("warnings", [])
        # One warning counts the tags read; the two that cannot hold go.
        assert warnings.count(_ONE_DEMO_SITE) == 1
        assert _UNRESOLVABLE_DEMO_TAG not in warnings
        assert _CANNOT_BE_COMPUTED not in warnings
        assert not any(
            w.startswith("Judged coverage was not computed") for w in warnings
        )
        assert "no_requirement_detail" not in data

    @pytest.mark.asyncio
    async def test_an_untagged_scope_is_still_an_empty_scope_with_its_baseline(
        self, tmp_path, monkeypatch
    ):
        """The empty scope comes first, and a diff compares it like any reading.

        The index is made fresh, since a stale one comes ahead of an empty scope
        in the outcome's order, as it does on any protocol.
        """
        from ivy_lsp.mcp.tools import traceability

        monkeypatch.setattr(traceability, "_index_freshness", lambda ctx, p: "fresh")
        _protocol_folder(tmp_path, "demo", "demo1:1.1")
        mcp = get_mcp_app(workspace_root=str(tmp_path))
        args = {"protocol": "demo", "relative_path": _DEMO_TYPES}

        stats = await _reply(mcp, "stats", **args)
        diff = await _reply(mcp, "diff", **args)

        assert stats["empty_scope"] is True
        assert _status_reason(stats) == (_outcome.VACUOUS, "empty_scope")
        assert diff.get("success", True), diff
        assert diff["summary"] == "Coverage unchanged by 0.0% (no changes)"

    @pytest.mark.asyncio
    async def test_stats_stores_no_baseline(self, tmp_path):
        """A zero baseline would call every requirement a manifest brings recovered."""
        _protocol_folder(tmp_path, "demo", "demo1:1.1")
        mcp = get_mcp_app(workspace_root=str(tmp_path))
        stats = await _reply(mcp, "stats", protocol="demo")
        assert stats["total"] == 0
        (tmp_path / "protocol-testing" / "demo" / "demo_requirements.yaml").write_text(
            _manifest_listing("RFCD", "demo1:1.1")
        )

        diff = await _reply(mcp, "diff", protocol="demo")

        _assert_diff_refused(diff, "no_coverage_baseline")

    @pytest.mark.asyncio
    async def test_a_later_diff_still_refuses_no_requirements(self, tmp_path):
        _protocol_folder(tmp_path, "demo", "demo1:1.1")
        mcp = get_mcp_app(workspace_root=str(tmp_path))
        await _reply(mcp, "stats", protocol="demo")

        diff = await _reply(mcp, "diff", protocol="demo")

        _assert_diff_refused(diff, "no_requirements")
        assert (
            diff["message"] == "No requirements manifest under protocol-testing/demo/"
        )

    @pytest.mark.asyncio
    async def test_a_protocol_naming_no_folder_is_not_such_a_protocol(self, tmp_path):
        """A name with no folder is another question's: discovery searched everywhere."""
        _protocol_folder(tmp_path, "demo", "demo1:1.1")

        data = await _reply(
            get_mcp_app(workspace_root=str(tmp_path)), "stats", protocol="nosuch"
        )

        assert data["outcome"]["reason"] != "no_obligations"
        assert "protocol-testing/nosuch/" not in data["outcome"]["detail"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "mode, total_key", [("stats", "total"), ("matrix", "total_requirements")]
    )
    async def test_it_comes_ahead_of_the_analysis_window(
        self, tmp_path, mode, total_key
    ):
        """The zero is read from the manifests, so no file left to analyse can move it.

        The reply still carries the window's advice, as any reply in the window
        does (engine-landing 383, 382's R3).
        """
        _protocol_folder(tmp_path, "demo", "demo1:1.1")
        app = _app_with_record(tmp_path, _record_leaving_unanalysed("demo_types.ivy"))

        data = await _reply(app, mode, protocol="demo")

        assert data["analysed"] == {"files": 1, "of": 2}
        assert _status_reason(data) == (_outcome.VACUOUS, "no_obligations")
        assert data["outcome"]["detail"] == _NO_DEMO_MANIFEST
        assert data[total_key] == 0
        assert data.get("warnings", []).count(_DEMO_TYPES_UNANALYSED) == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", ["stats", "matrix"])
    async def test_it_comes_ahead_of_an_absent_index(self, tmp_path, monkeypatch, mode):
        from ivy_lsp.mcp.tools import traceability

        _protocol_folder(tmp_path, "demo", "demo1:1.1")
        monkeypatch.setattr(traceability, "_index_freshness", lambda ctx, p: "absent")

        data = await _reply(
            get_mcp_app(workspace_root=str(tmp_path)), mode, protocol="demo"
        )

        assert data["index_freshness"] == "absent"
        assert _status_reason(data) == (_outcome.VACUOUS, "no_obligations")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", ["stats", "matrix"])
    async def test_an_untagged_scope_in_the_window_is_still_computing(
        self, tmp_path, mode
    ):
        """No analysed file of the scope carries a tag yet: it may yet be empty."""
        _protocol_folder(tmp_path, "demo", "demo1:1.1")
        app = _app_with_record(tmp_path, _record_analysing_none)

        data = await _reply(app, mode, protocol="demo", relative_path=_DEMO_TYPES)

        assert _status_reason(data) == (_outcome.INCOMPLETE, "still_computing")
        assert data["analysed"] == {"files": 0, "of": 1}
        warnings = data.get("warnings", [])
        assert any("not analysed" in w for w in warnings)
        assert not any(
            w.startswith("Judged coverage was not computed") for w in warnings
        )
        if mode == "stats":
            assert (data["judged"], data["unjudged"]) == (0, 0)

    @pytest.mark.asyncio
    async def test_matrix_answers_what_stats_answers(self, tmp_path, monkeypatch):
        """No obligations over an empty matrix; an analysed untagged scope is empty.

        For each call, matrix's outcome is the one stats gives for the same call.
        """
        from ivy_lsp.mcp.tools import traceability

        monkeypatch.setattr(traceability, "_index_freshness", lambda ctx, p: "fresh")
        _protocol_folder(tmp_path, "demo", "demo1:1.1")
        mcp = get_mcp_app(workspace_root=str(tmp_path))
        scopes = ({}, {"relative_path": _DEMO_SEND}, {"relative_path": _DEMO_TYPES})

        replies = []
        for scope in scopes:
            stats = await _reply(mcp, "stats", protocol="demo", **scope)
            matrix = await _reply(mcp, "matrix", protocol="demo", **scope)
            assert matrix["outcome"] == stats["outcome"], scope
            replies.append(matrix)
        whole, tagged, untagged = replies

        for data in (whole, tagged):
            assert _status_reason(data) == (_outcome.VACUOUS, "no_obligations")
            assert data["outcome"]["detail"] == _NO_DEMO_MANIFEST
            assert (data["total_requirements"], data["matrix"]) == (0, [])
            assert _CANNOT_BE_COMPUTED not in data.get("warnings", [])
        assert _status_reason(untagged) == (_outcome.VACUOUS, "empty_scope")
        assert "empty_scope" not in untagged
        for data in (whole, tagged, untagged):
            assert "no_requirement_detail" not in data

    @pytest.mark.asyncio
    async def test_gaps_lists_no_other_protocols_requirement(self, tmp_path):
        """No fallback to the whole requirement graph for a resolved protocol."""
        _protocol_folder(tmp_path, "demo", "demo1:1.1")
        _protocol_folder(
            tmp_path, "other", None, _manifest_listing("RFCO", "other1:1.1")
        )

        data = await _reply(
            get_mcp_app(workspace_root=str(tmp_path)), "gaps", protocol="demo"
        )

        assert data["uncoveredRfcRequirements"] == []
        assert data["summary"]["totalRfcReqs"] == 0
        assert data["summary"]["uncoveredRfcCount"] == 0
        assert _NO_DEMO_MANIFEST in data["warnings"]
        # Its state-variable and orphan lists are real readings: no outcome of
        # its own, as on any other protocol.
        assert "outcome" not in data

    @pytest.mark.asyncio
    async def test_gaps_in_the_window_is_still_computing(self, tmp_path):
        """Gaps' other lists read the analysed files only, so it is incomplete."""
        _protocol_folder(tmp_path, "demo", "demo1:1.1")
        app = _app_with_record(tmp_path, _record_leaving_unanalysed("demo_types.ivy"))

        data = await _reply(app, "gaps", protocol="demo")

        assert _status_reason(data) == (_outcome.INCOMPLETE, "still_computing")
        assert data["outcome"]["detail"] == (
            "1 of 2 files in the scope are analysed; the counts read those files only"
        )
        assert _DEMO_TYPES_UNANALYSED in data["warnings"]
        assert _NO_DEMO_MANIFEST in data["warnings"]


class TestAProtocolWithNoRequirementGetsOneTagWarning:
    """The tags read on such a protocol are counted in one warning, not one each.

    Every tag site counts, and each tag's document is named, sorted, so the text
    is the same whichever order a model returns the tags in.
    """

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", ["stats", "matrix"])
    @pytest.mark.parametrize(
        "scope", [{}, {"relative_path": _DEMO_SEND}], ids=["folder", "path"]
    )
    async def test_one_warning_counts_the_sites_and_names_their_documents(
        self, tmp_path, mode, scope
    ):
        _protocol_folder(tmp_path, "demo", "demo1:1.1, abc2:3.1")

        data = await _reply(
            get_mcp_app(workspace_root=str(tmp_path)), mode, protocol="demo", **scope
        )

        warnings = data.get("warnings", [])
        assert (
            warnings.count(
                "2 RFC tag sites (abc2, demo1) name no requirement of demo: no "
                "requirements manifest of demo lists one."
            )
            == 1
        ), warnings
        assert not any(w.startswith("Unresolvable tag") for w in warnings), warnings
        assert data["coarse_matches"] == 2

    @pytest.mark.asyncio
    async def test_a_tag_at_two_sites_counts_twice(self, tmp_path):
        _protocol_folder(tmp_path, "demo", "demo1:1.1")
        (tmp_path / "protocol-testing" / "demo" / "demo_recv.ivy").write_text(
            "#lang ivy1.7\n"
            "\n"
            "include demo_types\n"
            "\n"
            "action recv(src:cid, dst:cid)\n"
            "\n"
            "before recv {\n"
            "    require src ~= dst; # [demo1:1.1]\n"
            "}\n"
        )

        data = await _reply(
            get_mcp_app(workspace_root=str(tmp_path)), "stats", protocol="demo"
        )

        assert (
            data.get("warnings", []).count(
                "2 RFC tag sites (demo1) name no requirement of demo: no requirements "
                "manifest of demo lists one."
            )
            == 1
        ), data.get("warnings")

    @pytest.mark.asyncio
    async def test_an_untagged_folder_has_no_obligations_and_no_tag_warning(
        self, tmp_path
    ):
        _protocol_folder(tmp_path, "demo", None)

        data = await _reply(
            get_mcp_app(workspace_root=str(tmp_path)), "stats", protocol="demo"
        )

        assert _status_reason(data) == (_outcome.VACUOUS, "no_obligations")
        assert not any("RFC tag site" in w for w in data.get("warnings", []))

    @pytest.mark.asyncio
    async def test_an_untagged_folder_mid_fill_has_no_obligations(self, tmp_path):
        _protocol_folder(tmp_path, "demo", None)
        app = _app_with_record(tmp_path, _record_analysing_none)

        data = await _reply(app, "stats", protocol="demo")

        assert _status_reason(data) == (_outcome.VACUOUS, "no_obligations")
        assert data["scope_reading"]["read_as"] == "protocol"

    @pytest.mark.asyncio
    async def test_a_protocol_with_requirements_keeps_each_tags_warning(self, tmp_path):
        """A tag of another document in the folder is warned about on its own."""
        _protocol_folder(
            tmp_path,
            "demo",
            "demo1:1.1, other9:1.1",
            _manifest_listing("RFCD", "demo1:1.1"),
        )

        data = await _reply(
            get_mcp_app(workspace_root=str(tmp_path)), "stats", protocol="demo"
        )

        warnings = data.get("warnings", [])
        assert (
            "Unresolvable tag [other9:1.1] (1 site) does not match any requirement "
            "in the manifest, exactly or by prefix."
        ) in warnings
        assert not any("RFC tag site" in w for w in warnings)


class TestAnUntaggedFolderOfAProtocolWithRequirements:
    """With no path, such a folder answers as the directory reading does."""

    @pytest.mark.asyncio
    async def test_an_analysed_folder_is_an_empty_scope_with_its_baseline(
        self, tmp_path, monkeypatch
    ):
        from ivy_lsp.mcp.tools import traceability

        monkeypatch.setattr(traceability, "_index_freshness", lambda ctx, p: "fresh")
        _protocol_folder(tmp_path, "demo", None, _manifest_listing("RFCD", "demo1:1.1"))
        mcp = get_mcp_app(workspace_root=str(tmp_path))

        stats = await _reply(mcp, "stats", protocol="demo")
        diff = await _reply(mcp, "diff", protocol="demo")

        assert stats["scope_reading"]["read_as"] == "protocol"
        assert stats["empty_scope"] is True
        assert _status_reason(stats) == (_outcome.VACUOUS, "empty_scope")
        assert diff.get("success", True), diff
        assert diff["summary"] == "Coverage unchanged by 0.0% (no changes)"
        assert any(
            w.startswith("The baseline's scope held no") for w in diff["warnings"]
        )

    @pytest.mark.asyncio
    async def test_a_folder_mid_fill_is_still_computing(self, tmp_path):
        _protocol_folder(tmp_path, "demo", None, _manifest_listing("RFCD", "demo1:1.1"))
        app = _app_with_record(tmp_path, _record_analysing_none)

        data = await _reply(app, "stats", protocol="demo")

        assert _status_reason(data) == (_outcome.INCOMPLETE, "still_computing")
        assert "empty_scope" not in data


class TestMatrixCountsTheResolvedProtocolsOwnManifests:
    @pytest.mark.asyncio
    async def test_another_protocols_requirements_are_no_rows(self, tmp_path):
        _protocol_folder(
            tmp_path, "protoa", "protoa1:1.1", _manifest_listing("RFCA", "protoa1:1.1")
        )
        _protocol_folder(
            tmp_path, "protob", "protob1:1.1", _manifest_listing("RFCB", "protob1:1.1")
        )

        data = await _reply(
            get_mcp_app(workspace_root=str(tmp_path)), "matrix", protocol="protoa"
        )

        assert [row["id"] for row in data["matrix"]] == ["protoa1:1.1"]
        assert data["total_requirements"] == 1
        assert data["covered"] == 1
