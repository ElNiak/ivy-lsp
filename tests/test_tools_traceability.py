"""Tests for traceability tool module.

Covers:
- ivy_extract_requirements (structured and manifest output)
- Coverage diff against the baseline only stats sets, counting every uncovered ID
- ivy_coverage mode dispatch
- The files whose counted text is not the disk's, named by every coverage mode and
  by ivy_index
"""

import builtins
import errno
import io
import json
from pathlib import Path

import pytest

from ivy_lsp.core.semantic.rfc_annotations import tag_warning_sentence
from ivy_lsp.core.workspace.detection import detect_ivy_workspace
from ivy_lsp.infra.utils import response_cap
from ivy_lsp.mcp import outcome as _outcome
from ivy_lsp.mcp.startup import start_mcp
from tests.helpers.access_denied import deny_entering, deny_listing
from tests.helpers.fresh_index import write_fresh_index
from tests.helpers.mcp_helpers import extract_text, get_mcp_app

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
    async def test_a_diff_after_a_newer_stats_reads_the_new_baseline(
        self, annotated_workspace
    ):
        """A kept diff is dated by the baseline it read.

        A stats that replaces the baseline voids a diff kept against the old
        one, though no file, manifest or build moved since that diff finished.
        """
        mcp = get_mcp_app(workspace_root=str(annotated_workspace))

        async def call(mode: str) -> dict:
            args = {"mode": mode, "max_items": 0}
            return json.loads(extract_text(await mcp.call_tool("ivy_coverage", args)))

        assert (await call("stats"))["covered"] == 1
        monitor = annotated_workspace / "monitor.ivy"
        monitor.write_text(monitor.read_text().replace(" # [rfc9000:4.1]", ""))
        await mcp.call_tool("ivy_index", {})
        assert (await call("diff"))["new_gaps"] == ["rfc9000:4.1"]
        restats = await call("stats")
        assert restats["covered"] == 0
        assert "recovered_from" not in restats

        diff = await call("diff")

        assert "recovered_from" not in diff
        assert (diff["new_gaps"], diff["recovered"]) == ([], [])

    @pytest.mark.asyncio
    async def test_two_identical_stats_inside_the_window_run_once(
        self, annotated_workspace
    ):
        """A stats run moves the baseline itself, yet is still kept."""
        mcp = get_mcp_app(workspace_root=str(annotated_workspace))
        args = {"mode": "stats"}

        first = json.loads(extract_text(await mcp.call_tool("ivy_coverage", args)))
        second = json.loads(extract_text(await mcp.call_tool("ivy_coverage", args)))

        assert "recovered_from" not in first
        assert second["recovered_from"].startswith("ivy_coverage-")
        assert second["covered"] == first["covered"] == 1

    @pytest.mark.asyncio
    async def test_a_repeat_diff_with_no_stats_since_is_recovered(
        self, annotated_workspace
    ):
        """A diff stays recoverable, dated by its baseline.

        Through the real coverage body: the diff notes the baseline it reads,
        and a run that noted nothing would keep nothing.
        """
        mcp = get_mcp_app(workspace_root=str(annotated_workspace))

        async def call(mode: str) -> dict:
            args = {"mode": mode, "max_items": 0}
            return json.loads(extract_text(await mcp.call_tool("ivy_coverage", args)))

        assert (await call("stats"))["covered"] == 1
        first = await call("diff")
        second = await call("diff")

        assert "recovered_from" not in first
        assert second["recovered_from"].startswith("ivy_coverage-")
        assert second["delta_direction"] == first["delta_direction"] == "unchanged"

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
    async def test_a_protocol_with_no_folder_is_refused(self, tmp_path):
        """A protocol naming no folder is never read as one.

        Manifest discovery would then search every protocol's folder, and count
        requirements the caller did not ask about.
        """
        data = await _diff(get_mcp_app(workspace_root=str(tmp_path)), protocol="nosuch")
        assert data["outcome"]["reason"] == "invalid_argument"
        assert "'protocol'" in data["message"]
        assert "'nosuch'" in data["message"]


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
    async def test_a_zero_counted_before_a_manifest_existed_is_no_baseline(
        self, annotated_workspace
    ):
        """Its scope is not empty: the manifest that comes later lists what it tags."""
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

        _assert_diff_refused(await _scoped(mcp, "diff"), "no_coverage_baseline")

    @pytest.mark.asyncio
    async def test_the_rendered_diff_shows_the_empty_side_warning(
        self, annotated_workspace
    ):
        from ivy_lsp.mcp.tools.formatters import format_tool_body

        tagged = (annotated_workspace / "monitor.ivy").read_text()
        mcp = get_mcp_app(workspace_root=str(annotated_workspace))
        await _scoped(mcp, "stats")
        await _write_monitor(mcp, annotated_workspace, tagged, tag=False)

        rendered = format_tool_body("ivy_coverage", await _scoped(mcp, "diff"))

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

        _protocol_folder(
            tmp_path,
            "protob",
            "rfcb1:9.9",
            "rfc: RFCB\n"
            "requirements:\n"
            "  protob:1.1:\n"
            "    text: Sender MUST do B.\n"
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


class TestCoverageExactMatchAcrossSurfaces:
    @pytest.mark.asyncio
    async def test_stats_mode_excludes_coarse_tag_but_warns(self, coarse_tag_workspace):
        """ivy_coverage(mode='stats') must not credit a coarse tag."""
        mcp = get_mcp_app(workspace_root=str(coarse_tag_workspace))
        result = await mcp.call_tool("ivy_coverage", {"mode": "stats"})
        data = json.loads(extract_text(result))

        assert data["total"] == 3
        assert data["covered"] == 1  # only rfc9000:8.1, exact
        assert data["uncovered"] == 2
        assert any(s.startswith("Coarse tag [rfc9000:6]") for s in _tag_sentences(data))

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

        assert any(s.startswith("Coarse tag [rfc9000:6]") for s in _tag_sentences(data))


def _tag_sentences(data: dict) -> list[str]:
    """A coverage reply's tag warnings, each as one sentence."""
    return [tag_warning_sentence(entry) for entry in data.get("tag_warnings", [])]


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
        sentences = _tag_sentences(data)
        assert (
            "Coarse tag [rfc9000:4.6] (1 site) is not an exact requirement ID; it "
            "only resolves via prefix expansion to 2 requirement(s), none "
            f"credited as covered: {self.NAMED}. Use an exact tag per requirement."
        ) in sentences
        assert not any(s.startswith("Unresolvable tag") for s in sentences)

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
# Summary count alignment
# ---------------------------------------------------------------------------


class TestSummaryCountAlignment:
    def test_coverage_gaps_has_the_overlay_code(self):
        """The _ivy_coverage_gaps source sets totalRfcReqs in its overlay."""
        from ivy_lsp.mcp.tools import traceability

        source = Path(traceability.__file__).read_text()
        # The overlay block overrides totalRfcReqs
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
        [
            {"action": "status", "protocol": "all"},
            {"action": "status", "protocol": "bgp"},
            {},
        ],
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
    @pytest.mark.parametrize("files", [1, 3], ids=["window", "complete"])
    def test_no_row_repeats_the_count_the_advice_states(self, data, files):
        """In the window the advice warning states the count and why."""
        from ivy_lsp.mcp.tools.formatters import format_tool_result

        text = format_tool_result(
            "ivy_coverage", {**data, "analysed": {"files": files, "of": 3}}
        )

        assert "Analysed files" not in text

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
        assert data["total"] == 0
        assert (data["confirmed"], data["unconfirmed"]) == (0, 0)
        warnings = data.get("warnings", [])
        # One warning counts the tags read; the two that cannot hold go.
        assert warnings.count(_ONE_DEMO_SITE) == 1
        assert _UNRESOLVABLE_DEMO_TAG not in warnings
        assert not any(w.startswith("Read-backs were not consulted") for w in warnings)
        assert "no_requirement_detail" not in data

    @pytest.mark.asyncio
    async def test_an_untagged_scope_is_still_an_empty_scope_with_its_baseline(
        self, tmp_path
    ):
        """The empty scope comes first, and a diff compares it like any reading.

        The index is made fresh, since a stale one comes ahead of an empty scope
        in the outcome's order, as it does on any protocol.
        """
        _protocol_folder(tmp_path, "demo", "demo1:1.1")
        write_fresh_index(tmp_path, "demo")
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
        """A name with no folder is another question: discovery searched everywhere."""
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
    async def test_it_comes_ahead_of_an_absent_index(self, tmp_path, mode):
        """A protocol never indexed reads as one whose index is out of date."""
        _protocol_folder(tmp_path, "demo", "demo1:1.1")

        data = await _reply(
            get_mcp_app(workspace_root=str(tmp_path)), mode, protocol="demo"
        )

        assert data["index_freshness"] == "stale_major"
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
        assert not any(w.startswith("Read-backs were not consulted") for w in warnings)
        if mode == "stats":
            assert (data["confirmed"], data["unconfirmed"]) == (0, 0)

    @pytest.mark.asyncio
    async def test_matrix_answers_what_stats_answers(self, tmp_path):
        """No obligations over an empty matrix; an analysed untagged scope is empty.

        For each call, matrix's outcome is the one stats gives for the same call.
        """
        _protocol_folder(tmp_path, "demo", "demo1:1.1")
        write_fresh_index(tmp_path, "demo")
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

        assert (
            "Unresolvable tag [other9:1.1] (1 site) does not match any requirement "
            "in the manifest, exactly or by prefix."
        ) in _tag_sentences(data)
        assert not any("RFC tag site" in w for w in data.get("warnings", []))


class TestAnUntaggedFolderOfAProtocolWithRequirements:
    """With no path, such a folder answers as the directory reading does."""

    @pytest.mark.asyncio
    async def test_an_analysed_folder_is_an_empty_scope_with_its_baseline(
        self, tmp_path
    ):
        _protocol_folder(tmp_path, "demo", None, _manifest_listing("RFCD", "demo1:1.1"))
        write_fresh_index(tmp_path, "demo")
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


# ---------------------------------------------------------------------------
# A requirements manifest, or a folder of them, that a call could not read
# ---------------------------------------------------------------------------


_MORE = "protocol-testing/demo/more/more_requirements.yaml"
_MORE_NOT_READ = (
    f"Requirements manifest not read: {_MORE}: Failed to load: while parsing a "
    "flow node"
)


@pytest.fixture
def two_manifests(tmp_path) -> Path:
    """The demo protocol, its two requirements listed in one manifest each."""
    _protocol_folder(
        tmp_path, "demo", "demo1:1.1", _manifest_listing("RFCD", "demo1:1.1")
    )
    more = tmp_path / _MORE
    more.parent.mkdir()
    more.write_text(_manifest_listing("RFCD", "demo1:1.2"))
    return tmp_path


class TestAManifestThatCannotBeReadBesideOneThatCan:
    """The total misses what the manifest lists: the reply says so."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", ["stats", "matrix", "gaps"])
    @pytest.mark.parametrize("scope", [{"protocol": "demo"}, {}], ids=["demo", "all"])
    async def test_the_reply_names_the_file(self, two_manifests, mode, scope):
        (two_manifests / _MORE).write_text("requirements: [")
        # A second protocol, so that no call without one infers demo.
        _protocol_folder(
            two_manifests, "other", None, _manifest_listing("RFCO", "other1:1.1")
        )

        data = await _reply(
            get_mcp_app(workspace_root=str(two_manifests)), mode, **scope
        )

        assert data["warnings"].count(_MORE_NOT_READ) == 1

    @pytest.mark.asyncio
    async def test_the_smaller_total_is_no_baseline(self, two_manifests):
        """The baseline taken when every manifest was read stays the diff's."""
        mcp = get_mcp_app(workspace_root=str(two_manifests))
        whole = (two_manifests / _MORE).read_text()
        assert (await _reply(mcp, "stats", protocol="demo"))["total"] == 2

        (two_manifests / _MORE).write_text("requirements: [")
        assert (await _reply(mcp, "stats", protocol="demo"))["total"] == 1
        refused = await _reply(mcp, "diff", protocol="demo")

        _assert_diff_refused(refused, "environment_missing")
        assert refused["message"] == (
            f"Coverage not compared. {_MORE_NOT_READ}. A stats run of this scope "
            "stores no baseline while a manifest is not read, so an earlier one "
            "stays as it is."
        )

        (two_manifests / _MORE).write_text(whole)
        diff = await _reply(mcp, "diff", protocol="demo")
        assert diff["unchanged_uncovered"] == 1
        assert diff["summary"] == "Coverage unchanged by 0.0% (no changes)"

    @pytest.mark.asyncio
    async def test_with_no_baseline_yet_none_is_stored(self, two_manifests):
        mcp = get_mcp_app(workspace_root=str(two_manifests))
        whole = (two_manifests / _MORE).read_text()
        (two_manifests / _MORE).write_text("requirements: [")
        await _reply(mcp, "stats", protocol="demo")
        (two_manifests / _MORE).write_text(whole)

        diff = await _reply(mcp, "diff", protocol="demo")

        _assert_diff_refused(diff, "no_coverage_baseline")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", ["stats", "matrix", "gaps", "diff"])
    async def test_a_call_reads_each_manifest_once(
        self, two_manifests, monkeypatch, mode
    ):
        """One saved between two reads would leave a wrong zero, or a wrong warning."""
        (two_manifests / _MORE).write_text("requirements: [")
        mcp = get_mcp_app(workspace_root=str(two_manifests))
        await _reply(mcp, "stats", protocol="demo", relative_path=_DEMO_TYPES)
        opened, met = open, []

        def noted(file, *args, **kwargs):
            if str(file).endswith("_requirements.yaml"):
                met.append(Path(file).name)
            return opened(file, *args, **kwargs)

        with monkeypatch.context() as watched:
            watched.setattr(builtins, "open", noted)
            await _reply(mcp, mode, protocol="demo")

        assert sorted(met) == ["demo_requirements.yaml", "more_requirements.yaml"]


class TestACallThatNamesNoProtocolReadsTheManifestsAsTheyAre:
    """Its total and its warnings speak of the same files, read at the call."""

    @pytest.fixture
    def every_manifest(self, two_manifests) -> dict[Path, str]:
        """Two protocols' three manifests, broken, each with its whole text."""
        _protocol_folder(
            two_manifests, "other", None, _manifest_listing("RFCO", "other1:1.1")
        )
        whole = {
            path: path.read_text()
            for path in sorted(two_manifests.rglob("*_requirements.yaml"))
        }
        assert len(whole) == 3
        for path in whole:
            path.write_text("requirements: [")
        return whole

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", ["stats", "matrix", "gaps"])
    async def test_each_is_named_when_none_can_be_read(
        self, two_manifests, every_manifest, mode
    ):
        reply = await _reply(get_mcp_app(workspace_root=str(two_manifests)), mode)

        said = [w for w in reply["warnings"] if w.startswith("Requirements manifest")]
        assert len(said) == 3 and _MORE_NOT_READ in said
        if mode != "gaps":
            # Nothing was read, so nothing is said of the model or of its index.
            assert _status_reason(reply) == (_outcome.ERROR, "environment_missing")
            assert all(note in reply["outcome"]["detail"] for note in said)

    @pytest.mark.asyncio
    async def test_their_zero_is_no_baseline(self, two_manifests, every_manifest):
        mcp = get_mcp_app(workspace_root=str(two_manifests))
        assert (await _reply(mcp, "stats"))["total"] == 0

        refused = await _reply(mcp, "diff")
        _assert_diff_refused(refused, "environment_missing")
        assert _MORE_NOT_READ in refused["message"]

        for path, text in every_manifest.items():
            path.write_text(text)
        _assert_diff_refused(await _reply(mcp, "diff"), "no_coverage_baseline")

    @pytest.mark.asyncio
    async def test_one_repaired_since_the_model_was_built_is_counted(
        self, two_manifests, every_manifest
    ):
        more = two_manifests / _MORE
        for path in every_manifest.keys() - {more}:
            path.write_text(every_manifest[path])
        mcp = get_mcp_app(workspace_root=str(two_manifests))
        assert (await _reply(mcp, "stats"))["total"] == 2
        more.write_text(every_manifest[more])

        stats = await _reply(mcp, "stats")
        matrix = await _reply(mcp, "matrix")
        gaps = await _reply(mcp, "gaps")

        assert (stats["total"], stats["covered"]) == (3, 1)
        assert not any("not read" in w for w in stats.get("warnings", []))
        assert matrix["total_requirements"] == 3
        assert [r["id"] for r in gaps["uncoveredRfcRequirements"]] == [
            "demo1:1.2",
            "other1:1.1",
        ]
        assert (await _reply(mcp, "diff"))["unchanged_uncovered"] == 2

    @pytest.mark.asyncio
    async def test_one_broken_since_the_model_was_built_is_not_counted(
        self, two_manifests, every_manifest
    ):
        for path, text in every_manifest.items():
            path.write_text(text)
        mcp = get_mcp_app(workspace_root=str(two_manifests))
        assert (await _reply(mcp, "stats"))["total"] == 3
        (two_manifests / _MORE).write_text("requirements: [")

        stats = await _reply(mcp, "stats")
        gaps = await _reply(mcp, "gaps")

        assert stats["total"] == gaps["summary"]["totalRfcReqs"] == 2
        assert stats["warnings"].count(_MORE_NOT_READ) == 1
        assert [r["id"] for r in gaps["uncoveredRfcRequirements"]] == ["other1:1.1"]

    @pytest.mark.asyncio
    async def test_a_requirement_that_two_protocols_list_counts_once(self, tmp_path):
        """As the model holds it: one node per id."""
        for name in ("demo", "other"):
            _protocol_folder(
                tmp_path, name, None, _manifest_listing("RFCD", "demo1:1.1")
            )

        stats = await _reply(get_mcp_app(workspace_root=str(tmp_path)), "stats")

        assert stats["total"] == 1


class TestAProtocolNoneOfWhoseManifestsCanBeRead:
    """Each manifest is named once, by the outcome or by a warning."""

    @pytest.fixture
    def both_broken(self, two_manifests) -> Path:
        for path in two_manifests.rglob("*_requirements.yaml"):
            path.write_text("requirements: [")
        return two_manifests

    @staticmethod
    def _named(said: list[str] | str) -> list[int]:
        """How often *said* names each of the two manifests."""
        text = said if isinstance(said, str) else "\n".join(said)
        own = "protocol-testing/demo/demo_requirements.yaml"
        return [text.count(own), text.count(_MORE)]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", ["stats", "matrix"])
    async def test_the_outcome_names_each_and_no_warning_repeats_it(
        self, both_broken, mode
    ):
        reply = await _reply(
            get_mcp_app(workspace_root=str(both_broken)), mode, protocol="demo"
        )

        assert _status_reason(reply) == (_outcome.VACUOUS, "no_obligations")
        assert self._named(reply["outcome"]["detail"]) == [1, 1]
        assert self._named(reply.get("warnings", [])) == [0, 0]

    @pytest.mark.asyncio
    async def test_each_is_named_beside_a_folder_that_cannot_be_searched(
        self, both_broken, monkeypatch
    ):
        closed = both_broken / "protocol-testing" / "demo" / "closed"
        closed.mkdir()
        mcp = get_mcp_app(workspace_root=str(both_broken))
        await _reply(mcp, "stats", protocol="demo", relative_path=_DEMO_TYPES)
        deny_listing(monkeypatch, closed)

        said = {
            mode: (await _reply(mcp, mode, protocol="demo"))["warnings"]
            for mode in ("stats", "matrix", "gaps")
        }
        refused = await _reply(mcp, "diff", protocol="demo")

        _assert_diff_refused(refused, "environment_missing")
        said["diff"] = refused["message"]
        assert {mode: self._named(text) for mode, text in said.items()} == {
            mode: [1, 1] for mode in ("stats", "matrix", "gaps", "diff")
        }
        assert all(str(closed) in str(text) for text in said.values())

    @pytest.mark.asyncio
    async def test_each_is_named_on_an_empty_scope(self, both_broken):
        """Its outcome speaks of the scope alone, so a warning names them."""
        write_fresh_index(both_broken, "demo")
        mcp = get_mcp_app(workspace_root=str(both_broken))
        scope = {"protocol": "demo", "relative_path": _DEMO_TYPES}

        replies = {
            mode: await _reply(mcp, mode, **scope)
            for mode in ("stats", "matrix", "gaps", "diff")
        }

        assert {m: self._named(r.get("warnings", [])) for m, r in replies.items()} == {
            mode: [1, 1] for mode in replies
        }
        for mode in ("stats", "matrix"):
            assert _status_reason(replies[mode]) == (_outcome.VACUOUS, "empty_scope")
        assert replies["diff"]["summary"] == "Coverage unchanged by 0.0% (no changes)"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", ["stats", "matrix"])
    async def test_each_is_named_while_an_untagged_scope_is_not_analysed(
        self, both_broken, mode
    ):
        app = _app_with_record(
            both_broken, _record_leaving_unanalysed("demo_types.ivy")
        )

        reply = await _reply(app, mode, protocol="demo", relative_path=_DEMO_TYPES)

        assert reply["analysed"]["files"] < reply["analysed"]["of"]
        assert self._named(reply["warnings"]) == [1, 1]
        assert _status_reason(reply) == (_outcome.INCOMPLETE, "still_computing")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("met", ["closed", "empty"])
    async def test_one_that_is_whole_again_after_the_read_leaves_no_baseline(
        self, tmp_path, monkeypatch, met
    ):
        """The zero, its reason and the baseline speak of the one read of the call."""
        _protocol_folder(
            tmp_path, "demo", "demo1:1.1", _manifest_listing("RFCD", "demo1:1.1")
        )
        mcp = get_mcp_app(workspace_root=str(tmp_path))
        await _reply(mcp, "stats", protocol="demo", relative_path=_DEMO_TYPES)
        manifest = "protocol-testing/demo/demo_requirements.yaml"
        opened, met_so_far = open, []

        def whole_at_the_second(file, *args, **kwargs):
            if str(file).endswith(manifest):
                met_so_far.append(file)
                if len(met_so_far) == 1:
                    if met == "empty":
                        return io.StringIO("")
                    raise PermissionError(errno.EACCES, "Permission denied", file)
            return opened(file, *args, **kwargs)

        with monkeypatch.context() as saving:
            saving.setattr(builtins, "open", whole_at_the_second)
            stats = await _reply(mcp, "stats", protocol="demo")
        assert stats["total"] == 0
        assert _status_reason(stats) == (_outcome.VACUOUS, "no_obligations")
        assert self._reason[met] in stats["outcome"]["detail"]

        diff = await _reply(mcp, "diff", protocol="demo")

        _assert_diff_refused(diff, "no_coverage_baseline")

    _reason = {
        "closed": "cannot be read or entered. Change its permissions",
        "empty": "Manifest root is not a mapping",
    }


class TestAWorkspaceWithNoRequirement:
    """A call without a protocol answers for it as one with a protocol does."""

    _NONE = (
        "No requirements manifest in the workspace lists a requirement, so there is "
        "no requirement to cover: this is a fact about the workspace, not about "
        "coverage"
    )

    @pytest.fixture
    def workspace(self, tmp_path) -> Path:
        """Two tagged protocols; demo's manifest lists its tag's requirement."""
        _protocol_folder(
            tmp_path, "demo", "demo1:1.1", _manifest_listing("RFCD", "demo1:1.1")
        )
        _protocol_folder(tmp_path, "other", "demo1:1.2")
        return tmp_path

    @pytest.mark.asyncio
    @pytest.mark.parametrize("deleted", [True, False], ids=["deleted", "never there"])
    async def test_it_has_no_obligations_whatever_the_model_holds(
        self, workspace, deleted
    ):
        manifest = workspace / "protocol-testing/demo/demo_requirements.yaml"
        if not deleted:
            manifest.unlink()
        mcp = get_mcp_app(workspace_root=str(workspace))
        await _reply(mcp, "stats", relative_path=_DEMO_TYPES)  # builds the model
        manifest.unlink(missing_ok=True)

        for mode in ("stats", "matrix"):
            data = await _reply(mcp, mode)
            assert _status_reason(data) == (_outcome.VACUOUS, "no_obligations")
            assert data["outcome"]["detail"] == self._NONE
            assert data["warnings"] == [
                "2 RFC tag sites (demo1) name no requirement of the workspace: no "
                "requirements manifest of the workspace lists one."
            ]
            assert data.get("total", data.get("total_requirements")) == 0

        gaps = await _reply(mcp, "gaps")
        assert gaps["uncoveredRfcRequirements"] == []
        assert gaps["summary"]["totalRfcReqs"] == 0
        assert self._NONE in gaps["warnings"]

    @pytest.mark.asyncio
    async def test_its_zero_is_no_baseline(self, workspace):
        manifest = workspace / "protocol-testing/demo/demo_requirements.yaml"
        text = manifest.read_text()
        manifest.unlink()
        mcp = get_mcp_app(workspace_root=str(workspace))
        await _reply(mcp, "stats")

        _assert_diff_refused(await _reply(mcp, "diff"), "no_requirements")
        manifest.write_text(text)
        _assert_diff_refused(await _reply(mcp, "diff"), "no_coverage_baseline")

    @pytest.mark.asyncio
    async def test_a_manifest_that_lists_none_is_named(self, workspace):
        name = "protocol-testing/demo/demo_requirements.yaml"
        (workspace / name).write_text("rfc: RFCD\nrequirements:\n")

        data = await _reply(get_mcp_app(workspace_root=str(workspace)), "stats")

        assert _status_reason(data) == (_outcome.VACUOUS, "no_obligations")
        assert data["outcome"]["detail"] == self._NONE.replace(
            " requirement, so",
            f" requirement: {name}: Missing 'requirements' field, so",
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", ["stats", "matrix"])
    async def test_a_folder_that_cannot_be_searched_may_hold_one(
        self, workspace, monkeypatch, mode
    ):
        mcp = get_mcp_app(workspace_root=str(workspace))
        await _reply(mcp, "stats", relative_path=_DEMO_TYPES)
        deny_listing(monkeypatch, workspace / "protocol-testing" / "demo")

        data = await _reply(mcp, mode)

        assert _status_reason(data) == (_outcome.ERROR, "environment_missing")
        assert "Folder not searched for manifests: " in data["outcome"]["detail"]
        assert not any("RFC tag site" in w for w in data["warnings"])

    @pytest.mark.asyncio
    @pytest.mark.parametrize("others", [None, "rfc: RFCO\nrequirements: {}\n"])
    @pytest.mark.parametrize(
        ("excluded", "left_out"),
        [
            (
                ["protocol-testing/demo"],
                "protocol-testing/demo/ is not searched: the project excludes "
                "protocol-testing/demo",
            ),
            (
                ["protocol-testing"],
                "protocol-testing/ is not searched: the project excludes "
                "protocol-testing",
            ),
        ],
        ids=["one protocol", "all"],
    )
    async def test_a_folder_the_project_excludes_may_hold_one(
        self, workspace, excluded, left_out, others
    ):
        """Its zero is then no fact about the workspace."""
        name = "protocol-testing/other/other_requirements.yaml"
        if others is not None:
            (workspace / name).write_text(others)
        (workspace / "top.ivy").write_text(
            "#lang ivy1.7\n\naction act\n\nbefore act {\n"
            "    require false; # [demo1:1.1]\n}\n"
        )
        (workspace / ".ivyworkspace").write_text(
            json.dumps({"version": 3, "exclude_paths": excluded})
        )
        mcp = start_mcp(
            workspace_root=str(workspace),
            ws_config=detect_ivy_workspace(start_dir=str(workspace)),
            _return_app=True,
        )
        read = others is not None and excluded != ["protocol-testing"]
        none = "No requirements manifest in the workspace lists a requirement"
        if read:
            none += f": {name}: no requirement listed"
        said = f"{none}. {left_out}"

        for mode in ("stats", "matrix"):
            data = await _reply(mcp, mode)
            assert _status_reason(data) == (_outcome.VACUOUS, "no_obligations")
            assert data["outcome"]["detail"] == (
                f"{said}, so there is no requirement to cover"
            )
            assert "warnings" not in data
        gaps = await _reply(mcp, "gaps")
        assert f"{said}, so there is no requirement to cover" in gaps["warnings"]
        refused = await _reply(mcp, "diff")
        _assert_diff_refused(refused, "no_requirements")
        assert refused["message"] == said

    @pytest.mark.asyncio
    @pytest.mark.parametrize("held", [True, False], ids=["holds one", "holds none"])
    @pytest.mark.parametrize(
        ("folder", "protocol", "about"),
        [
            ("protocol-testing/demo/sub", None, "the workspace"),
            ("protocol-testing/demo/sub", "demo", "the protocol"),
            ("old", None, "the workspace"),
        ],
        ids=["of every protocol", "of the protocol", "of a root without protocols"],
    )
    async def test_an_excluded_folder_further_down_is_named_when_it_holds_one(
        self, workspace, folder, protocol, about, held
    ):
        """One without a manifest hides nothing, so the zero stays a fact."""
        manifest = workspace / "protocol-testing/demo/demo_requirements.yaml"
        text = manifest.read_text()
        manifest.unlink()
        if folder == "old":
            (workspace / "protocol-testing").rename(workspace / "specs")
        (workspace / folder / "deep").mkdir(parents=True)
        # An old copy of a workspace is searched as any other folder.
        (workspace / folder / "protocol-testing").mkdir()
        if held:
            (workspace / folder / "deep/demo_requirements.yaml").write_text(text)
        (workspace / ".ivyworkspace").write_text(
            json.dumps({"version": 3, "exclude_paths": [folder]})
        )
        mcp = start_mcp(
            workspace_root=str(workspace),
            ws_config=detect_ivy_workspace(start_dir=str(workspace)),
            _return_app=True,
        )
        scope = {"protocol": protocol} if protocol else {}
        left_out = f". {folder}/ is not searched: the project excludes {folder}"
        fact = f": this is a fact about {about}, not about coverage"

        for mode in ("stats", "matrix"):
            data = await _reply(mcp, mode, **scope)
            assert _status_reason(data) == (_outcome.VACUOUS, "no_obligations")
            detail = data["outcome"]["detail"]
            assert (left_out in detail) is held
            assert detail.endswith("no requirement to cover" + ("" if held else fact))

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("excluded", "protocol", "about"),
        [
            ("protocol-testing/demo/notes.ivy", None, "the workspace"),
            ("protocol-testing/demo/notes.ivy", "demo", "the protocol"),
            ("protocol-testing/demo/linked", None, "the workspace"),
            ("protocol-testing/demo/linked/deep", "demo", "the protocol"),
            ("linked", None, "the workspace"),
            ("../sibling", None, "the workspace"),
        ],
        ids=[
            "a file, of all",
            "a file, of the protocol",
            "a link",
            "a folder below a link",
            "a link, of a root without protocols",
            "outside the root",
        ],
    )
    async def test_an_excluded_path_that_no_search_would_enter_is_not_named(
        self, tmp_path, excluded, protocol, about
    ):
        """A file holds none, and no search goes outside the root or follows a link."""
        root = tmp_path / "root"
        (root / "specs").mkdir(parents=True)
        (tmp_path / "sibling/deep").mkdir(parents=True)
        (tmp_path / "sibling/deep/demo_requirements.yaml").write_text(
            "rfc: DEMO1\nrequirements:\n  'demo1:1.1':\n    text: t\n"
        )
        if excluded.startswith("protocol-testing"):
            demo = root / "protocol-testing/demo"
            demo.mkdir(parents=True)
            (demo / "notes.ivy").write_text("#lang ivy1.7\n")
            (demo / "linked").symlink_to(tmp_path / "sibling")
        elif excluded == "linked":
            (root / "linked").symlink_to(tmp_path / "sibling")
        (root / ".ivyworkspace").write_text(
            json.dumps({"version": 3, "exclude_paths": [excluded]})
        )
        mcp = start_mcp(
            workspace_root=str(root),
            ws_config=detect_ivy_workspace(start_dir=str(root)),
            _return_app=True,
        )

        data = await _reply(
            mcp, "stats", **({"protocol": protocol} if protocol else {})
        )

        assert _status_reason(data) == (_outcome.VACUOUS, "no_obligations")
        detail = data["outcome"]["detail"]
        assert "is not searched" not in detail
        assert detail.endswith(f": this is a fact about {about}, not about coverage")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("linked", [False, True], ids=["a folder", "a link"])
    async def test_an_excluded_folder_that_may_not_be_looked_at_is_named(
        self, tmp_path, linked, monkeypatch
    ):
        """What it holds is not known. The protocol's own folder may be a link."""
        root = tmp_path.resolve()
        demo = root / "protocol-testing/demo"
        demo.parent.mkdir(parents=True)
        if linked:
            (root / "specs").mkdir()
            demo.symlink_to(root / "specs")
        (demo / "shut/sub").mkdir(parents=True)
        excluded = "protocol-testing/demo/shut/sub"
        (root / ".ivyworkspace").write_text(
            json.dumps({"version": 3, "exclude_paths": [excluded]})
        )
        mcp = start_mcp(
            workspace_root=str(root),
            ws_config=detect_ivy_workspace(start_dir=str(root)),
            _return_app=True,
        )
        deny_entering(monkeypatch, (demo / "shut").resolve())

        data = await _reply(mcp, "stats", protocol="demo")

        assert _status_reason(data) == (_outcome.VACUOUS, "no_obligations")
        assert data["outcome"]["detail"].endswith(
            f". {excluded}/ is not searched: the project excludes {excluded}, so there "
            "is no requirement to cover"
        )

    @pytest.mark.asyncio
    async def test_a_path_with_no_tag_is_an_empty_scope(self, workspace):
        (workspace / "protocol-testing/demo/demo_requirements.yaml").unlink()
        (workspace / "top.ivy").write_text("#lang ivy1.7\n\ntype cid\n")

        data = await _reply(
            get_mcp_app(workspace_root=str(workspace)), "stats", relative_path="top.ivy"
        )

        assert data["empty_scope"] is True
        assert data["outcome"]["reason"] == "empty_scope"


class TestAnEmptyScopeNamesWhatWasNotSearched:
    """Its zero is a fact about the scope, so it is a baseline all the same."""

    @pytest.mark.asyncio
    async def test_stats_names_the_folder_and_stores_its_baseline(
        self, two_manifests, monkeypatch
    ):
        write_fresh_index(two_manifests, "demo")
        mcp = get_mcp_app(workspace_root=str(two_manifests))
        scope = {"protocol": "demo", "relative_path": _DEMO_TYPES}
        more = (two_manifests / _MORE).parent

        with monkeypatch.context() as closed:
            deny_listing(closed, more)
            stats = await _reply(mcp, "stats", **scope)
        diff = await _reply(mcp, "diff", **scope)

        assert stats["warnings"] == [
            f"Folder not searched for manifests: {more} cannot be read or entered. "
            "Change its permissions."
        ]
        assert _status_reason(stats) == (_outcome.VACUOUS, "empty_scope")
        assert diff["summary"] == "Coverage unchanged by 0.0% (no changes)"

    @pytest.mark.asyncio
    async def test_stats_names_a_manifest_that_cannot_be_read(self, two_manifests):
        """The diff of that scope compares with it, and names the manifest too."""
        (two_manifests / _MORE).write_text("requirements: [")
        mcp = get_mcp_app(workspace_root=str(two_manifests))
        scope = {"protocol": "demo", "relative_path": _DEMO_TYPES}

        stats = await _reply(mcp, "stats", **scope)
        diff = await _reply(mcp, "diff", **scope)

        assert stats["empty_scope"] is True
        assert stats["warnings"] == [_MORE_NOT_READ]
        assert diff["summary"] == "Coverage unchanged by 0.0% (no changes)"
        assert diff["warnings"][0] == _MORE_NOT_READ

    @pytest.mark.asyncio
    async def test_with_every_folder_searched_it_warns_of_nothing(self, two_manifests):
        stats = await _reply(
            get_mcp_app(workspace_root=str(two_manifests)),
            "stats",
            protocol="demo",
            relative_path=_DEMO_TYPES,
        )

        assert stats["empty_scope"] is True
        assert "warnings" not in stats


# ---------------------------------------------------------------------------
# Gaps sets the instance expansions apart from the model's own state variables
# ---------------------------------------------------------------------------


class TestGapsListsInstanceExpansionsLast:
    @pytest.mark.asyncio
    async def test_a_cut_list_loses_the_expansions_first(self, tmp_path):
        folder = tmp_path / "protocol-testing" / "demo"
        folder.mkdir(parents=True)
        # The instances stand first, so the file's order alone puts them first.
        (folder / "demo_state.ivy").write_text(
            "#lang ivy1.7\n"
            "type t\n"
            "module ops = {\n"
            "    individual cnt : t\n"
            "}\n"
            "instance v1 : ops\n"
            "instance v2 : ops\n"
            "individual own : t\n"
        )
        mcp = get_mcp_app(workspace_root=str(tmp_path))

        whole = await _reply(mcp, "gaps", protocol="demo")
        cut = json.loads(
            extract_text(
                await mcp.call_tool(
                    "ivy_coverage", {"mode": "gaps", "protocol": "demo", "max_items": 2}
                )
            )
        )

        named = [
            (v["qualifiedName"], v["expansion"]) for v in whole["unguardedStateVars"]
        ]
        assert named == [("own", False), ("v1.cnt", True), ("v2.cnt", True)]
        assert cut["unguardedStateVars"] == whole["unguardedStateVars"][:2]
        assert cut["unguarded_vars_total"] == 3
        for data in (whole, cut):
            assert data["summary"]["unguardedCount"] == 3
            assert data["summary"]["unguardedExpansionCount"] == 2

    @pytest.mark.asyncio
    async def test_the_counts_stay_whole_when_the_size_limit_cuts_the_list(
        self, tmp_path, monkeypatch
    ):
        folder = tmp_path / "protocol-testing" / "demo"
        folder.mkdir(parents=True)
        (folder / "demo_state.ivy").write_text(
            "#lang ivy1.7\n"
            "type t\n"
            "module ops = {\n"
            "    individual cnt : t\n"
            "}\n"
            "instance v1 : ops\n"
            "individual own : t\n"
        )
        monkeypatch.setattr(response_cap, "MAX_RESPONSE_BYTES", 1)

        data = await _reply(
            get_mcp_app(workspace_root=str(tmp_path)), "gaps", protocol="demo"
        )

        assert data["unguardedStateVars"] == []
        assert data["unguarded_vars_total"] == 2
        assert data["summary"]["unguardedCount"] == 2
        assert data["summary"]["unguardedExpansionCount"] == 1
