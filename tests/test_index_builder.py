"""Tests for ivy_lsp.lsp.index_builder module."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import ivy  # noqa: F401
import pytest
from _ivy_samples import SAMPLE_IVY_MAIN, SAMPLE_IVY_TYPES

from ivy_lsp.core.workspace.context import (
    CORRUPT_MANIFEST,
    NO_STORED_INDEX,
    WorkspaceContext,
    protocol_directories,
    read_manifest,
    read_stored_manifests,
)
from ivy_lsp.core.workspace.detection import WorkspaceConfig, detect_ivy_workspace
from ivy_lsp.infra.utils.hashing import file_sha256 as _file_sha256
from ivy_lsp.lsp.index_builder import (
    INDEX_FORMAT_VERSION,
    TIER_LEXER,
    IndexBuilder,
    cli_index,
    listed_protocol_dir,
)
from ivy_lsp.mcp.model_builder import (
    merge_stored_requirement_graphs,
    stored_index_faults,
)
from tests.helpers.mcp_child import ivy_lsp_root
from tests.helpers.mcp_helpers import extract_text, get_mcp_app

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# Broken syntax file for error recovery testing.
SAMPLE_IVY_BROKEN = """\
#lang ivy1.7
this is not valid ivy {{{{{
"""

QUIC_REQUIREMENTS = """\
rfc: RFC9000
requirements:
  rfc9000:4.1:
    text: An endpoint MUST name a packet.
    section: '4.1'
    level: MUST
    layer: transport
    testable: true
"""

# File with server_behavior in name (for tester role detection).
SAMPLE_IVY_SERVER_BEHAVIOR = """\
#lang ivy1.7

type server_flag
"""


def _make_protocol_workspace(tmp_path, protocol, files):
    """Create a workspace with protocol-testing/<protocol>/ structure.

    Args:
        tmp_path: Base workspace directory (pathlib.Path).
        protocol: Protocol name (e.g. "quic").
        files: Dict mapping filename to content.

    Returns:
        Tuple of (workspace_root, protocol_dir) as strings.
    """
    ws_root = str(tmp_path)
    proto_dir = tmp_path / "protocol-testing" / protocol
    proto_dir.mkdir(parents=True, exist_ok=True)

    for filename, content in files.items():
        # Support nested paths (e.g. "subdir/file.ivy")
        filepath = proto_dir / filename
        filepath.parent.mkdir(parents=True, exist_ok=True)
        filepath.write_text(content)

    return ws_root, str(proto_dir)


def _make_workspace_config(ws_root):
    """Create a minimal WorkspaceConfig."""
    return WorkspaceConfig(
        workspace_root=ws_root,
        detected_by="test",
    )


def _read_index_json(protocol_dir, filename):
    """Read a JSON file from .ivy-index/."""
    path = os.path.join(protocol_dir, ".ivy-index", filename)
    with open(path) as f:
        return json.load(f)


def _stored_graph(ws_root, protocol):
    """Load the stored index and return *protocol*'s requirement graph.

    Its scopes are keyed by paths relative to the protocol directory.
    """
    context = WorkspaceContext(
        workspace_root=ws_root,
        project_type="fallback",
        workspace_config=_make_workspace_config(ws_root),
    )
    context.load_indexes()
    graph = context.protocol_indexes[protocol].requirement_graph
    assert graph is not None
    return graph


# ---------------------------------------------------------------------------
# Test 1: Build from temp workspace - verify all output files created
# ---------------------------------------------------------------------------


class TestBuildProtocol:
    """Test build_protocol produces all expected output files."""

    def test_all_output_files_created(self, tmp_path):
        ws_root, proto_dir = _make_protocol_workspace(
            tmp_path,
            "quic",
            {
                "main.ivy": SAMPLE_IVY_MAIN,
                "types.ivy": SAMPLE_IVY_TYPES,
            },
        )
        config = _make_workspace_config(ws_root)
        builder = IndexBuilder(ws_root, config)

        summary = builder.build_protocol(proto_dir)

        assert summary["protocol"] == "quic"
        assert summary["files"] == 2
        assert summary["status"] == "ok"
        assert summary["elapsed_ms"] > 0

        index_dir = os.path.join(proto_dir, ".ivy-index")
        assert os.path.isdir(index_dir)
        assert os.path.isfile(os.path.join(index_dir, "manifest.json"))
        assert os.path.isfile(os.path.join(index_dir, "symbols.json"))
        assert os.path.isfile(os.path.join(index_dir, "includes.json"))
        assert os.path.isfile(os.path.join(index_dir, "exports.json"))
        assert os.path.isfile(os.path.join(index_dir, "requirements.json"))

    def test_empty_protocol_dir(self, tmp_path):
        """Building an empty dir returns status='empty'."""
        ws_root, proto_dir = _make_protocol_workspace(tmp_path, "empty", {})
        config = _make_workspace_config(ws_root)
        builder = IndexBuilder(ws_root, config)

        summary = builder.build_protocol(proto_dir)
        assert summary["status"] == "empty"
        assert summary["files"] == 0


# ---------------------------------------------------------------------------
# Test 2: Verify manifest.json has correct structure and file entries
# ---------------------------------------------------------------------------


class TestManifest:
    """Test manifest.json structure."""

    def test_manifest_structure(self, tmp_path):
        ws_root, proto_dir = _make_protocol_workspace(
            tmp_path,
            "quic",
            {
                "main.ivy": SAMPLE_IVY_MAIN,
                "types.ivy": SAMPLE_IVY_TYPES,
            },
        )
        config = _make_workspace_config(ws_root)
        builder = IndexBuilder(ws_root, config)
        builder.build_protocol(proto_dir)

        manifest = _read_index_json(proto_dir, "manifest.json")

        assert manifest["version"] == INDEX_FORMAT_VERSION
        assert manifest["protocol"] == "quic"
        assert "created_at" in manifest
        assert "builder_version" in manifest
        assert manifest["default_parse_tier"] in ("ast", "lexer", "regex")
        assert "files" in manifest

        files = manifest["files"]
        assert "main.ivy" in files
        assert "types.ivy" in files

        entry = files["main.ivy"]
        assert "mtime" in entry
        assert "size" in entry
        assert entry["size"] > 0
        assert "sha256" in entry
        assert len(entry["sha256"]) == 64  # SHA-256 hex length
        assert entry["completeness"] in ("complete", "partial")
        assert entry["parse_tier"] in ("ast", "lexer", "regex")


# ---------------------------------------------------------------------------
# Test 3: Verify symbols.json has symbols for each file
# ---------------------------------------------------------------------------


class TestSymbols:
    """Test symbols.json content."""

    def test_symbols_per_file(self, tmp_path):
        ws_root, proto_dir = _make_protocol_workspace(
            tmp_path,
            "quic",
            {
                "main.ivy": SAMPLE_IVY_MAIN,
                "types.ivy": SAMPLE_IVY_TYPES,
            },
        )
        config = _make_workspace_config(ws_root)
        builder = IndexBuilder(ws_root, config)
        builder.build_protocol(proto_dir)

        symbols = _read_index_json(proto_dir, "symbols.json")

        assert "main.ivy" in symbols
        assert "types.ivy" in symbols

        # main.ivy should have at least: packet type, send action, recv action
        main_syms = symbols["main.ivy"]
        assert len(main_syms) >= 2  # At least type and actions
        names = {s["name"] for s in main_syms}
        assert "packet" in names or "send" in names

        # types.ivy should have cid and quic_packet_type
        types_syms = symbols["types.ivy"]
        assert len(types_syms) >= 1
        type_names = {s["name"] for s in types_syms}
        assert "cid" in type_names or "quic_packet_type" in type_names


# ---------------------------------------------------------------------------
# Test 4: Verify includes.json has edges
# ---------------------------------------------------------------------------


class TestIncludes:
    """Test includes.json edges."""

    def test_include_edges(self, tmp_path):
        ws_root, proto_dir = _make_protocol_workspace(
            tmp_path,
            "quic",
            {
                "main.ivy": SAMPLE_IVY_MAIN,
                "types.ivy": SAMPLE_IVY_TYPES,
            },
        )
        config = _make_workspace_config(ws_root)
        builder = IndexBuilder(ws_root, config)
        builder.build_protocol(proto_dir)

        includes = _read_index_json(proto_dir, "includes.json")

        # main.ivy includes types -> should have edge main.ivy -> types.ivy
        assert "main.ivy" in includes
        assert "types.ivy" in includes["main.ivy"]


# ---------------------------------------------------------------------------
# Test 5: Verify test scopes are stored in the requirement graph alone
# ---------------------------------------------------------------------------


class TestScopes:
    """A build stores each test's scope in the requirement graph, and only there."""

    def test_the_stored_graph_holds_a_scope_with_its_closure_role_and_actions(
        self, tmp_path
    ):
        ws_root, proto_dir = _make_protocol_workspace(
            tmp_path,
            "quic",
            {
                "main.ivy": SAMPLE_IVY_MAIN,
                "types.ivy": SAMPLE_IVY_TYPES,
            },
        )
        config = _make_workspace_config(ws_root)
        builder = IndexBuilder(ws_root, config)
        builder.build_protocol(proto_dir)

        # main.ivy has exports -> it has a scope
        scope = _stored_graph(ws_root, "quic").get_test_scope("main.ivy")
        assert scope is not None
        assert scope.test_file == "main.ivy"
        assert scope.tester_role == "unknown"
        assert scope.exported_actions == {"send"}
        assert scope.imported_actions == {"recv"}

        # The include closure should include types.ivy
        assert scope.include_closure == {"main.ivy", "types.ivy"}

    def test_a_build_writes_no_scopes_folder(self, tmp_path):
        ws_root, proto_dir = _make_protocol_workspace(
            tmp_path,
            "quic",
            {"main.ivy": SAMPLE_IVY_MAIN, "types.ivy": SAMPLE_IVY_TYPES},
        )

        summary = IndexBuilder(ws_root, _make_workspace_config(ws_root)).build_protocol(
            proto_dir
        )

        assert summary["status"] == "ok"
        assert summary["tests"] == 1
        assert not os.path.lexists(os.path.join(proto_dir, ".ivy-index", "scopes"))

    def test_a_build_removes_the_scopes_folder_an_earlier_build_left(self, tmp_path):
        ws_root, proto_dir = _make_protocol_workspace(
            tmp_path,
            "quic",
            {"main.ivy": SAMPLE_IVY_MAIN, "types.ivy": SAMPLE_IVY_TYPES},
        )
        scopes_dir = os.path.join(proto_dir, ".ivy-index", "scopes")
        os.makedirs(scopes_dir)
        for name in ("_meta.json", "main.json"):
            with open(os.path.join(scopes_dir, name), "w") as f:
                f.write("[]")

        summary = IndexBuilder(ws_root, _make_workspace_config(ws_root)).build_protocol(
            proto_dir
        )

        assert summary["status"] == "ok"
        assert not os.path.lexists(os.path.join(scopes_dir, "_meta.json"))
        assert not os.path.lexists(os.path.join(scopes_dir, "main.json"))
        assert not os.path.lexists(scopes_dir)

    def test_a_scopes_link_is_removed_as_a_link_and_its_target_is_kept(self, tmp_path):
        # A removal that followed the link would delete files outside the
        # index, so only the link itself may go.
        ws_root, proto_dir = _make_protocol_workspace(
            tmp_path,
            "quic",
            {"main.ivy": SAMPLE_IVY_MAIN, "types.ivy": SAMPLE_IVY_TYPES},
        )
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "kept.json").write_text("[]")
        index_dir = os.path.join(proto_dir, ".ivy-index")
        os.makedirs(index_dir)
        link = os.path.join(index_dir, "scopes")
        os.symlink(str(outside), link, target_is_directory=True)

        summary = IndexBuilder(ws_root, _make_workspace_config(ws_root)).build_protocol(
            proto_dir
        )

        assert summary["status"] == "ok"
        assert not os.path.lexists(link)
        assert outside.is_dir()
        assert sorted(os.listdir(outside)) == ["kept.json"]
        assert (outside / "kept.json").read_text() == "[]"

    def test_the_stored_graph_holds_one_scope_per_listed_test_with_its_kind(
        self, tmp_path
    ):
        base = "quic_tests/server_tests/quic_server_test.ivy"
        stream = "quic_tests/server_tests/quic_server_test_stream.ivy"
        ws_root, proto_dir = _make_protocol_workspace(
            tmp_path,
            "quic",
            {
                "main.ivy": SAMPLE_IVY_MAIN,
                "types.ivy": SAMPLE_IVY_TYPES,
                base: "#lang ivy1.7\n\ntype packet\naction send(p: packet)\n"
                "export send\n",
                stream: "#lang ivy1.7\n\ninclude quic_server_test\n",
            },
        )
        builder = IndexBuilder(ws_root, _make_workspace_config(ws_root))
        summary = builder.build_protocol(proto_dir)

        graph = _stored_graph(ws_root, "quic")
        kinds = {test_file: scope.kind for test_file, scope in graph.iter_test_scopes()}
        assert kinds == {
            "main.ivy": "harness",
            base: "entry_point",
            stream: "entry_point",
        }
        assert len(graph.list_test_files()) == summary["tests"]


# ---------------------------------------------------------------------------
# Test 6: Test --fast mode (Tier 2 only)
# ---------------------------------------------------------------------------


class TestFastMode:
    """Test fast=True uses Tier 2 (lexer) only."""

    def test_fast_mode_tier_2(self, tmp_path):
        ws_root, proto_dir = _make_protocol_workspace(
            tmp_path,
            "quic",
            {
                "main.ivy": SAMPLE_IVY_MAIN,
                "types.ivy": SAMPLE_IVY_TYPES,
            },
        )
        config = _make_workspace_config(ws_root)
        builder = IndexBuilder(ws_root, config, fast=True)
        summary = builder.build_protocol(proto_dir)

        assert summary["status"] == "ok"

        manifest = _read_index_json(proto_dir, "manifest.json")
        assert manifest["default_parse_tier"] == "lexer"

        # In fast mode, files should not be parsed with tier 1 (ast)
        # They should be lexer or regex
        for rel_path, entry in manifest["files"].items():
            assert entry["parse_tier"] in (
                "lexer",
                "regex",
            ), f"{rel_path} used tier {entry['parse_tier']} in fast mode"


# ---------------------------------------------------------------------------
# Test 7: Test check_status returns correct staleness
# ---------------------------------------------------------------------------


class TestCheckStatus:
    """Test check_status method."""

    def test_fresh_index(self, tmp_path):
        ws_root, proto_dir = _make_protocol_workspace(
            tmp_path,
            "quic",
            {
                "main.ivy": SAMPLE_IVY_MAIN,
                "types.ivy": SAMPLE_IVY_TYPES,
            },
        )
        config = _make_workspace_config(ws_root)
        builder = IndexBuilder(ws_root, config)
        builder.build_protocol(proto_dir)

        status = builder.check_status(proto_dir)
        assert status["protocol"] == "quic"
        assert status["status"] == "fresh"
        assert status["changed_files"] == 0
        assert status["total_files"] == 2

    def test_stale_after_modification(self, tmp_path):
        ws_root, proto_dir = _make_protocol_workspace(
            tmp_path,
            "quic",
            {
                "main.ivy": SAMPLE_IVY_MAIN,
            },
        )
        config = _make_workspace_config(ws_root)
        builder = IndexBuilder(ws_root, config)
        builder.build_protocol(proto_dir)

        # Genuinely modify the file, then move its mtime well clear of the
        # one-second tolerance. Content is what decides: this test used to
        # change the mtime ALONE via os.utime and still expect stale, which is
        # the behaviour that made `apt` permanently stale_major -- a PANTHER run
        # rewrites its mirrored sources with byte-identical content, so 121 of
        # 330 files drifted in mtime while every sha256 still matched, forcing a
        # ~13-minute rebuild on every model load against a 600s budget. The
        # mtime-only case is now covered by
        # tests/test_staleness_agreement.py::test_mtime_drift_with_identical_content_reads_fresh.
        main_path = os.path.join(proto_dir, "main.ivy")
        with open(main_path, "w") as f:
            f.write(SAMPLE_IVY_MAIN + "\nrelation added_by_test\n")
        future_time = time.time() + 100
        os.utime(main_path, (future_time, future_time))

        status = builder.check_status(proto_dir)
        assert status["status"] in ("stale_minor", "stale_major")
        assert status["changed_files"] >= 1

    def test_no_index_returns_stale_major(self, tmp_path):
        ws_root, proto_dir = _make_protocol_workspace(
            tmp_path,
            "quic",
            {"main.ivy": SAMPLE_IVY_MAIN},
        )
        config = _make_workspace_config(ws_root)
        builder = IndexBuilder(ws_root, config)

        # Don't build, just check status
        status = builder.check_status(proto_dir)
        assert status["status"] == "stale_major"


# ---------------------------------------------------------------------------
# Test 8: Test build_all finds multiple protocols
# ---------------------------------------------------------------------------


class TestBuildAll:
    """Test build_all discovers and builds multiple protocols."""

    def test_build_all_multiple_protocols(self, tmp_path):
        # Create two protocol directories
        for protocol, content in [
            ("quic", SAMPLE_IVY_MAIN),
            ("minip", SAMPLE_IVY_TYPES),
        ]:
            proto_dir = tmp_path / "protocol-testing" / protocol
            proto_dir.mkdir(parents=True, exist_ok=True)
            (proto_dir / "test.ivy").write_text(content)

        ws_root = str(tmp_path)
        config = _make_workspace_config(ws_root)
        builder = IndexBuilder(ws_root, config, force=True)

        summaries = builder.build_all()
        assert len(summaries) == 2

        protocols = {s["protocol"] for s in summaries}
        assert "quic" in protocols
        assert "minip" in protocols

    def test_build_all_skips_fresh(self, tmp_path):
        proto_dir = tmp_path / "protocol-testing" / "quic"
        proto_dir.mkdir(parents=True, exist_ok=True)
        (proto_dir / "test.ivy").write_text(SAMPLE_IVY_TYPES)

        ws_root = str(tmp_path)
        config = _make_workspace_config(ws_root)

        # First build
        builder = IndexBuilder(ws_root, config, force=True)
        builder.build_all()

        # Second build without force: should skip
        builder2 = IndexBuilder(ws_root, config, force=False)
        summaries = builder2.build_all()
        assert len(summaries) == 1
        assert summaries[0]["status"] == "skipped_fresh"

    def test_build_all_empty_workspace(self, tmp_path):
        ws_root = str(tmp_path)
        config = _make_workspace_config(ws_root)
        builder = IndexBuilder(ws_root, config)

        summaries = builder.build_all()
        assert summaries == []


_STATUS_KEYS = {"protocol", "status", "changed_files", "total_files"}
_REFUSED_STATUS_KEYS = _STATUS_KEYS | {"refusal", "rebuild_with"}


def _restamp_manifest(proto_dir, version):
    """Rewrite the stored manifest's format version, leaving everything else."""
    path = os.path.join(proto_dir, ".ivy-index", "manifest.json")
    with open(path) as f:
        manifest = json.load(f)
    manifest["version"] = version
    with open(path, "w") as f:
        json.dump(manifest, f)


async def _call(ws_root, tool, **arguments):
    """The reply of one MCP tool call on the workspace, as a mapping."""
    reply = await get_mcp_app(ws_root).call_tool(tool, arguments)
    return json.loads(extract_text(reply))


class TestAnIndexOfAnotherFormatIsStale:
    """An index stored in another format reads stale_major, so it is rebuilt."""

    def _built(self, tmp_path):
        ws_root, proto_dir = _make_protocol_workspace(
            tmp_path, "quic", {"test.ivy": SAMPLE_IVY_TYPES}
        )
        builder = IndexBuilder(ws_root, _make_workspace_config(ws_root), force=True)
        builder.build_protocol(proto_dir)
        return ws_root, proto_dir

    def test_an_old_format_index_of_unchanged_sources_reads_stale_major(self, tmp_path):
        ws_root, proto_dir = self._built(tmp_path)
        _restamp_manifest(proto_dir, INDEX_FORMAT_VERSION - 1)

        status = IndexBuilder(ws_root, _make_workspace_config(ws_root)).check_status(
            proto_dir
        )

        assert status["status"] == "stale_major"
        assert set(status) == _REFUSED_STATUS_KEYS
        assert status["refusal"] == (
            f"its format version is {INDEX_FORMAT_VERSION - 1}; "
            f"this engine reads {INDEX_FORMAT_VERSION}"
        )
        assert status["rebuild_with"] == (
            'ivy_index(protocol="quic"), or `ivy_lsp index <protocol dir>` in a shell'
        )

    def test_a_status_with_no_refusal_carries_none(self, tmp_path):
        """No stored index, and one whose every file changed: no refusal to name."""
        ws_root, proto_dir = _make_protocol_workspace(
            tmp_path, "quic", {"test.ivy": SAMPLE_IVY_TYPES}
        )
        builder = IndexBuilder(ws_root, _make_workspace_config(ws_root))
        unbuilt = builder.check_status(proto_dir)
        builder.build_protocol(proto_dir)
        source = os.path.join(proto_dir, "test.ivy")
        with open(source, "a") as f:
            f.write("type added_since\n")
        os.utime(source, (1, 1))

        changed = builder.check_status(proto_dir)

        assert unbuilt["status"] == changed["status"] == "stale_major"
        assert set(unbuilt) == set(changed) == _STATUS_KEYS

    def test_the_status_command_prints_the_refusal(self, tmp_path, capsys):
        _, proto_dir = self._built(tmp_path)
        (tmp_path / ".ivyworkspace").write_text("{}")
        _restamp_manifest(proto_dir, INDEX_FORMAT_VERSION - 1)

        assert cli_index(["--status", proto_dir]) == 0

        printed = json.loads(capsys.readouterr().out)
        assert printed["refusal"].startswith("its format version is ")
        assert "ivy_index" in printed["rebuild_with"]

    async def test_the_tools_status_carries_the_refusal(self, tmp_path):
        ws_root, proto_dir = self._built(tmp_path)
        _restamp_manifest(proto_dir, INDEX_FORMAT_VERSION - 1)

        reply = await _call(ws_root, "ivy_index", protocol="quic", action="status")

        assert reply["status"] == "stale_major"
        assert reply["refusal"].startswith("its format version is ")
        assert reply["rebuild_with"].startswith('ivy_index(protocol="quic")')

    @pytest.mark.parametrize("name", ["quic copy", "quic.bak", "all"])
    def test_a_folder_the_tool_cannot_name_is_built_in_a_shell(self, tmp_path, name):
        """ivy_index refuses such a name, and reads "all" as every protocol."""
        _, proto_dir = self._built(tmp_path)
        copied = os.path.join(os.path.dirname(proto_dir), name)
        shutil.copytree(proto_dir, copied)
        builder = IndexBuilder(str(tmp_path), _make_workspace_config(str(tmp_path)))

        status = builder.check_status(copied)

        assert status["refusal"] == "it was built for the protocol 'quic'"
        assert status["rebuild_with"] == "`ivy_lsp index <protocol dir>` in a shell"

    @pytest.mark.parametrize("marked", ["workspace", "protocol"])
    @pytest.mark.parametrize(
        ("source", "excluded"),
        [
            ("test.ivy", "protocol-testing/quic"),
            ("part/test.ivy", "protocol-testing/quic/part/"),
            ("build/test.ivy", "protocol-testing/other"),
        ],
        ids=["excluded-whole", "in-an-excluded-folder", "in-a-folder-never-searched"],
    )
    def test_no_call_is_named_when_a_build_finds_no_file(
        self, tmp_path, source, excluded, marked
    ):
        """The refused index stays: a build answers empty and writes nothing."""
        ws_root, proto_dir = _make_protocol_workspace(
            tmp_path, "quic", {source: SAMPLE_IVY_TYPES}
        )
        os.makedirs(os.path.join(proto_dir, ".ivy-index"))
        with open(os.path.join(proto_dir, ".ivy-index", "manifest.json"), "w") as f:
            json.dump({"version": INDEX_FORMAT_VERSION - 1, "files": {}}, f)
        marker = {"version": 3, "exclude_paths": [excluded]}
        if marked == "protocol":
            marker["workspace_root_offset"] = "../.."
        folder = ws_root if marked == "workspace" else proto_dir
        with open(os.path.join(folder, ".ivyworkspace"), "w") as f:
            json.dump(marker, f)
        builder = IndexBuilder(ws_root, detect_ivy_workspace(ws_root))

        assert builder.build_protocol(proto_dir)["status"] == "empty"
        status = builder.check_status(proto_dir)

        assert status["refusal"].startswith("its format version is ")
        assert "rebuild_with" not in status

    @pytest.mark.parametrize(
        "marker",
        [
            {"version": 3, "workspace_layers": [{"include_paths": ["x"]}]},
            {
                "version": "3",
                "workspace_layers": [{"id": "x", "include_paths": ["x"]}],
            },
        ],
        ids=["layer-without-id", "version-as-text"],
    )
    async def test_a_faulty_marker_hides_no_status(
        self, tmp_path, monkeypatch, capsys, marker
    ):
        """The status names the call all the same: that build names the marker."""
        ws_root, proto_dir = self._built(tmp_path)
        _make_protocol_workspace(tmp_path, "udp", {"test.ivy": SAMPLE_IVY_TYPES})
        (tmp_path / ".ivyworkspace").write_text('{"version": 3}')
        (tmp_path / "x").mkdir()  # a layer of folders that are not there costs nothing
        _restamp_manifest(proto_dir, INDEX_FORMAT_VERSION - 1)
        faulty = os.path.join(proto_dir, ".ivyworkspace")
        with open(faulty, "w") as f:
            json.dump(marker, f)
        builder = IndexBuilder(ws_root, detect_ivy_workspace(ws_root))

        [error] = builder.build_protocol(proto_dir)["errors"]
        assert f"The marker {faulty} is faulty: " in error
        status = builder.check_status(proto_dir)

        assert status["refusal"].startswith("its format version is ")
        assert status["rebuild_with"].startswith('ivy_index(protocol="quic")')
        told = await _call(ws_root, "ivy_index", protocol="all", action="status")
        assert [r["protocol"] for r in told["status_reports"]] == ["quic", "udp"]
        assert told["status_reports"][0] == status
        monkeypatch.chdir(ws_root)
        capsys.readouterr()
        assert cli_index(["--status", "--all"]) == 0
        printed = capsys.readouterr().out
        assert '"protocol": "quic"' in printed and '"protocol": "udp"' in printed

    @pytest.mark.parametrize(
        ("folder", "marker"),
        [
            ("", {"exclude_paths": 7}),
            ("protocol-testing/quic", {"exclude_paths": 7}),
            ("protocol-testing/udp", {"exclude_paths": [7]}),
        ],
        ids=["the-roots", "its-own", "another-protocols"],
    )
    def test_a_fault_in_what_a_marker_excludes_fails_no_build(
        self, tmp_path, caplog, folder, marker
    ):
        """One warning names that marker, and what the others exclude is left out."""
        ws_root, proto_dir = self._built(tmp_path)
        _make_protocol_workspace(tmp_path, "udp", {"test.ivy": SAMPLE_IVY_TYPES})
        (tmp_path / "panther_ivy.py").write_text("")
        _restamp_manifest(proto_dir, INDEX_FORMAT_VERSION - 1)
        places = {"", "protocol-testing/quic", "protocol-testing/udp"}
        for place in places:
            written = {"version": 3, "exclude_paths": [f"protocol-testing/{place}x"]}
            if place:
                written["workspace_root_offset"] = "../.."
            if place == folder:
                written.update(marker)
            (tmp_path / place / ".ivyworkspace").write_text(json.dumps(written))
        builder = IndexBuilder(ws_root, detect_ivy_workspace(ws_root))

        assert "rebuild_with" in builder.check_status(proto_dir)
        assert builder.build_protocol(proto_dir)["status"] == "ok"

        assert _read_index_json(proto_dir, "manifest.json")["exclude_paths"] == sorted(
            f"protocol-testing/{place}x" for place in places - {folder}
        )
        faulty = os.path.join(os.path.realpath(ws_root), folder, ".ivyworkspace")
        told = [
            r.getMessage() for r in caplog.records if ".ivyworkspace" in r.getMessage()
        ]
        assert len(told) == 1 and told[0].startswith(f"{faulty} excludes no folder")

    def test_a_manifest_without_a_format_reads_stale_major(self, tmp_path):
        ws_root, proto_dir = self._built(tmp_path)
        path = os.path.join(proto_dir, ".ivy-index", "manifest.json")
        with open(path) as f:
            manifest = json.load(f)
        del manifest["version"]
        with open(path, "w") as f:
            json.dump(manifest, f)

        status = IndexBuilder(ws_root, _make_workspace_config(ws_root)).check_status(
            proto_dir
        )

        assert status["status"] == "stale_major"

    def test_a_bootstrap_stub_manifest_reads_stale_major(self, tmp_path):
        """The MCP bootstrap's stub: format 1, every file's mtime and digest."""
        ws_root, proto_dir = _make_protocol_workspace(
            tmp_path, "quic", {"test.ivy": SAMPLE_IVY_TYPES}
        )
        source = os.path.join(proto_dir, "test.ivy")
        index_dir = os.path.join(proto_dir, ".ivy-index")
        os.makedirs(index_dir)
        with open(os.path.join(index_dir, "manifest.json"), "w") as f:
            json.dump(
                {
                    "version": 1,
                    "protocol": "quic",
                    "files": {
                        "test.ivy": {
                            "mtime": os.path.getmtime(source),
                            "size": os.path.getsize(source),
                            "sha256": _file_sha256(source),
                        }
                    },
                },
                f,
            )

        status = IndexBuilder(ws_root, _make_workspace_config(ws_root)).check_status(
            proto_dir
        )

        assert status["status"] == "stale_major"

    def test_a_current_format_index_of_unchanged_sources_reads_fresh(self, tmp_path):
        ws_root, proto_dir = self._built(tmp_path)

        status = IndexBuilder(ws_root, _make_workspace_config(ws_root)).check_status(
            proto_dir
        )

        assert status["status"] == "fresh"
        assert set(status) == _STATUS_KEYS

    def test_build_all_rebuilds_an_old_format_index(self, tmp_path):
        ws_root, proto_dir = self._built(tmp_path)
        _restamp_manifest(proto_dir, INDEX_FORMAT_VERSION - 1)

        summaries = IndexBuilder(
            ws_root, _make_workspace_config(ws_root), force=False
        ).build_all()

        assert [s["status"] for s in summaries] == ["ok"]
        manifest = _read_index_json(proto_dir, "manifest.json")
        assert manifest["version"] == INDEX_FORMAT_VERSION


class TestADamagedManifestIsRefused:
    """Every reader takes it for no index of this engine's, and a build replaces it."""

    @pytest.mark.parametrize(
        "written",
        [
            b"{nope",
            b"",
            b"[]",
            b'"text"',
            b'{"version": "\xff"}',
            b"[" * 200_000,
            f'{{"version": {INDEX_FORMAT_VERSION}, "files": [1]}}'.encode(),
        ],
        ids=["half", "nothing", "list", "text", "no-utf-8", "deep", "files-in-a-list"],
    )
    async def test_it_stops_no_other_protocol_and_a_build_replaces_it(
        self, tmp_path, caplog, written
    ):
        ws_root, quic = _make_protocol_workspace(
            tmp_path, "quic", {"test.ivy": SAMPLE_IVY_TYPES}
        )
        _make_protocol_workspace(tmp_path, "udp", {"test.ivy": SAMPLE_IVY_TYPES})
        builder = IndexBuilder(ws_root, _make_workspace_config(ws_root))
        builder.build_all()
        (Path(quic) / ".ivy-index" / "manifest.json").write_bytes(written)

        status = builder.check_status(quic)

        assert status == {
            "protocol": "quic",
            "status": "stale_major",
            "changed_files": 0,
            "total_files": 0,
            "refusal": CORRUPT_MANIFEST,
            "rebuild_with": 'ivy_index(protocol="quic"), or `ivy_lsp index '
            "<protocol dir>` in a shell",
        }
        told = await _call(ws_root, "ivy_index", protocol="all", action="status")
        assert [r["status"] for r in told["status_reports"]] == ["stale_major", "fresh"]
        assert told["status_reports"][0] == status
        assert [m.refusal for m in read_stored_manifests(ws_root)] == [
            CORRUPT_MANIFEST,
            None,
        ]
        caplog.clear()
        context = WorkspaceContext.load(ws_root)
        assert context.list_protocols() == ["udp"]
        assert context.index_refusals == {"quic": CORRUPT_MANIFEST}
        assert f"{CORRUPT_MANIFEST}; rebuild it with ivy_index(" in caplog.text
        built = {s["protocol"]: s["status"] for s in builder.build_all()}
        assert built == {"quic": "ok", "udp": "skipped_fresh"}
        assert builder.check_status(quic)["status"] == "fresh"

    @pytest.mark.parametrize(
        "damage",
        [
            {"mtime": "2026-01-01"},
            {"mtime": [1]},
            {"mtime": 10**400},
            {"mtime": None},
            None,
        ],
        ids=["text", "list", "too-large", "null", "no-entry"],
    )
    def test_a_file_whose_recorded_time_is_no_number_counts_as_changed(
        self, tmp_path, damage
    ):
        """The other protocols load, and a build of all protocols repairs the index."""
        ws_root, quic = _make_protocol_workspace(
            tmp_path, "quic", {"test.ivy": SAMPLE_IVY_TYPES, "b.ivy": SAMPLE_IVY_MAIN}
        )
        _make_protocol_workspace(tmp_path, "udp", {"test.ivy": SAMPLE_IVY_TYPES})
        builder = IndexBuilder(ws_root, _make_workspace_config(ws_root))
        builder.build_all()
        path = Path(quic) / ".ivy-index" / "manifest.json"
        manifest = json.loads(path.read_text())
        entry = manifest["files"]["test.ivy"]
        manifest["files"]["test.ivy"] = damage and {**entry, **damage}
        path.write_text(json.dumps(manifest))
        changed_and_total = (1, len(manifest["files"] | manifest["foreign_files"]))

        status = builder.check_status(quic)

        assert status["status"] == "stale_major"
        assert (status["changed_files"], status["total_files"]) == changed_and_total
        loaded = WorkspaceContext.load(ws_root).protocol_indexes
        assert loaded["udp"].staleness.status == "fresh"
        staleness = loaded["quic"].staleness
        assert (staleness.changed_files, staleness.total_files) == changed_and_total
        assert [m.staleness for m in read_stored_manifests(ws_root)] == [
            "stale_major",
            "fresh",
        ]
        built = {s["protocol"]: s["status"] for s in builder.build_all()}
        assert built == {"quic": "ok", "udp": "skipped_fresh"}
        assert builder.check_status(quic)["status"] == "fresh"

    @pytest.mark.parametrize("written", [None, "null", "[]"])
    def test_a_warning_names_a_file_that_holds_no_manifest(
        self, tmp_path, caplog, written
    ):
        """A file that is not there is none, and no warning speaks of it."""
        path = tmp_path / "manifest.json"
        if written is not None:
            path.write_text(written)

        assert read_manifest(str(tmp_path)) is None

        assert (str(path) in caplog.text) == (written is not None)

    def test_a_build_of_that_protocol_alone_replaces_it(self, tmp_path):
        ws_root, quic = _make_protocol_workspace(
            tmp_path, "quic", {"test.ivy": SAMPLE_IVY_TYPES}
        )
        manifest = Path(quic) / ".ivy-index" / "manifest.json"
        manifest.parent.mkdir()
        manifest.write_text("[]")
        builder = IndexBuilder(ws_root, _make_workspace_config(ws_root))

        assert builder.build_protocol(quic)["status"] == "ok"
        assert builder.check_status(quic)["status"] == "fresh"


class TestAProtocolWithNothingToIndexIsEmpty:
    """Its status says what a build of it answers, so no reader waits for an index."""

    @pytest.mark.parametrize("stored", [None, {}], ids=["no-manifest", "no-files"])
    @pytest.mark.parametrize(
        ("source", "excluded"),
        [
            ("test.ivy", ["protocol-testing/quic"]),
            ("part/test.ivy", ["protocol-testing/quic/part"]),
            ("test/test.ivy", []),
        ],
        ids=["excluded-whole", "in-an-excluded-folder", "in-a-folder-never-searched"],
    )
    def test_when_a_build_finds_none_of_its_sources(
        self, tmp_path, source, excluded, stored
    ):
        ws_root, quic = _make_protocol_workspace(
            tmp_path, "quic", {source: SAMPLE_IVY_TYPES}
        )
        marker = {"version": 3, "exclude_paths": excluded}
        (tmp_path / ".ivyworkspace").write_text(json.dumps(marker))
        if stored is not None:
            index = Path(quic) / ".ivy-index"
            index.mkdir()
            manifest = {"version": INDEX_FORMAT_VERSION, "files": stored}
            (index / "manifest.json").write_text(json.dumps(manifest))
        builder = IndexBuilder(ws_root, detect_ivy_workspace(ws_root))

        status = builder.check_status(quic)

        assert status == {
            "protocol": "quic",
            "status": "empty",
            "changed_files": 0,
            "total_files": 0,
        }
        assert builder.build_protocol(quic)["status"] == status["status"]

    @pytest.mark.parametrize("closed", ["", "part"], ids=["whole", "its-folder"])
    def test_but_not_when_a_folder_of_it_is_closed(self, tmp_path, closed):
        """It may hold sources, so nothing says that there is none."""
        ws_root, quic = _make_protocol_workspace(
            tmp_path, "quic", {"part/test.ivy": SAMPLE_IVY_TYPES}
        )
        builder = IndexBuilder(ws_root, _make_workspace_config(ws_root))
        folder = Path(quic) / closed
        folder.chmod(0)
        try:
            status = builder.check_status(quic)
        finally:
            folder.chmod(0o755)
        assert status["status"] == "stale_major"

    def test_a_folder_that_is_not_there_is_empty(self, tmp_path):
        builder = IndexBuilder(str(tmp_path), _make_workspace_config(str(tmp_path)))
        gone = tmp_path / "protocol-testing" / "gone"
        assert builder.check_status(str(gone))["status"] == "empty"


class TestTheExcludedFoldersOfABuild:
    """An index is out of date when a folder that can hold a file of it changed.

    Changed is whether a marker excludes the folder.
    """

    QUIC = "protocol-testing/quic"
    OLD = f"{QUIC}/old"

    @pytest.fixture
    def built(self, tmp_path):
        """A workspace whose root's marker excludes OLD, and quic's index of it."""
        self._mark(tmp_path, [self.OLD, "doc"])
        ws_root, proto_dir = _make_protocol_workspace(
            tmp_path,
            "quic",
            {"test.ivy": SAMPLE_IVY_TYPES, "old/gone.ivy": SAMPLE_IVY_TYPES},
        )
        self._builder(ws_root).build_protocol(proto_dir)
        return ws_root, proto_dir

    def _mark(self, folder, excluded, **fields):
        marker = {"version": 3, "exclude_paths": excluded, **fields}
        (folder / ".ivyworkspace").write_text(json.dumps(marker))

    def _builder(self, ws_root):
        return IndexBuilder(ws_root, detect_ivy_workspace(ws_root))

    def _statuses(self, ws_root, proto_dir):
        """The status as the builder, the load and the start-time read give it."""
        told = self._builder(ws_root).check_status(proto_dir)
        loaded = WorkspaceContext.load(ws_root).protocol_indexes["quic"].staleness
        [stored] = read_stored_manifests(ws_root)
        assert told["status"] == loaded.status == stored.staleness
        assert told.get("reason") == loaded.reason == stored.reason
        return told

    @pytest.mark.parametrize(
        "written",
        [
            ["doc", OLD],
            [f"./{OLD}/", "doc", OLD, "doc/"],
            ["{root}/protocol-testing/quic/old", "x/../doc", ""],
            [f"{OLD}/deep/er", OLD, f"{OLD}/deep", "doc"],
        ],
        ids=["other-order", "twice", "in-full", "with-folders-below-it"],
    )
    def test_the_same_folders_in_other_words_leave_it_fresh(
        self, tmp_path, built, written
    ):
        self._mark(tmp_path, [path.format(root=tmp_path) for path in written])
        status = self._statuses(*built)
        assert status["status"] == "fresh"
        assert set(status) == _STATUS_KEYS

    @pytest.mark.parametrize(
        ("excluded", "reason"),
        [
            (
                [OLD, "doc", f"{QUIC}/b", f"{QUIC}/a"],
                f"excluded since: {QUIC}/a, {QUIC}/b",
            ),
            (["doc"], f"no longer excluded: {OLD}"),
            (
                ["new", f"{QUIC}/new"],
                f"excluded since: {QUIC}/new; no longer excluded: {OLD}",
            ),
        ],
    )
    def test_other_folders_make_it_stale_and_are_named(
        self, tmp_path, built, caplog, excluded, reason
    ):
        self._mark(tmp_path, excluded)
        status = self._statuses(*built)
        assert status == {
            "protocol": "quic",
            "status": "stale_major",
            "changed_files": 0,
            "total_files": 1,
            "reason": f"it was built with other excluded folders ({reason})",
            "rebuild_with": 'ivy_index(protocol="quic"), or `ivy_lsp index '
            "<protocol dir>` in a shell",
        }
        assert any(
            r.levelname == "WARNING"
            and f"{status['reason']}; rebuild it with {status['rebuild_with']}"
            in r.getMessage()
            for r in caplog.records
        )

    def test_who_asks_why_it_is_not_taken_is_told_the_folders(self, tmp_path, built):
        """The check at start and the merge give the reason after the status."""
        ws_root, proto_dir = built
        self._mark(tmp_path, ["doc"])
        why = f"stale_major: {self._statuses(ws_root, proto_dir)['reason']}"

        assert stored_index_faults(read_stored_manifests(ws_root)) == {"quic": why}
        merge = merge_stored_requirement_graphs(
            WorkspaceContext.load(ws_root).protocol_indexes, ws_root, lambda: True
        )
        assert merge.skipped == [f"quic({why})"]

    def test_a_folder_that_holds_none_of_its_files_leaves_it_fresh(
        self, tmp_path, built
    ):
        """Neither excluded since nor no longer, by whichever marker."""
        elsewhere = ["new", "protocol-testing/udp", f"{self.QUIC}ker", "/else/quic"]
        self._mark(tmp_path, [self.OLD, *elsewhere])
        status = self._statuses(*built)
        assert status["status"] == "fresh"
        assert set(status) == _STATUS_KEYS

    def test_a_folder_above_the_protocols_counts(self, tmp_path, built):
        self._mark(tmp_path, [self.OLD, "protocol-testing"])
        reason = self._builder(built[0]).check_status(built[1])["reason"]
        assert reason.endswith("(excluded since: protocol-testing)")

    @pytest.mark.parametrize(
        ("excluded", "reason"),
        [
            ([QUIC], f"excluded since: {QUIC}"),
            ([QUIC, f"{QUIC}/new"], f"excluded since: {QUIC}"),
            ([f"{OLD}/x", f"{OLD}/y"], f"no longer excluded: {OLD}"),
        ],
        ids=["wider", "wider-and-one-below-it", "narrower"],
    )
    def test_only_what_the_other_list_does_not_cover_is_named(
        self, tmp_path, built, excluded, reason
    ):
        ws_root, proto_dir = built
        self._mark(tmp_path, [*excluded, "doc"])
        status = self._builder(ws_root).check_status(proto_dir)
        assert status["status"] == "stale_major"
        assert status["reason"].endswith(f"({reason})")

    def test_an_entry_below_another_markers_can_go(self, tmp_path):
        """What is read stays the same, so the index is up to date."""
        self._mark(tmp_path, [self.OLD])
        ws_root, proto_dir = _make_protocol_workspace(
            tmp_path,
            "quic",
            {"test.ivy": SAMPLE_IVY_TYPES, "old/x/gone.ivy": SAMPLE_IVY_TYPES},
        )
        udp = tmp_path / "protocol-testing" / "udp"
        udp.mkdir()
        offset = {"workspace_root_offset": "../.."}
        self._mark(udp, [f"{self.OLD}/x"], **offset)
        self._builder(ws_root).build_protocol(proto_dir)
        recorded = _read_index_json(proto_dir, "manifest.json")["exclude_paths"]
        assert recorded == [self.OLD, f"{self.OLD}/x"]
        self._mark(udp, [], **offset)
        assert self._statuses(ws_root, proto_dir)["status"] == "fresh"

    def test_a_linked_protocol_goes_by_its_place_below_the_link(self, tmp_path):
        """No build leaves it out for where that leads, or by another link."""
        (tmp_path / "ext" / "quic").mkdir(parents=True)
        (tmp_path / "protocol-testing").mkdir()
        (tmp_path / self.QUIC).symlink_to(tmp_path / "ext" / "quic", True)
        (tmp_path / "named").symlink_to(tmp_path / self.QUIC, True)
        self._mark(tmp_path, [])
        ws_root, proto_dir = _make_protocol_workspace(
            tmp_path, "quic", {"test.ivy": SAMPLE_IVY_TYPES, "x/b.ivy": "#lang ivy1.7"}
        )
        assert self._builder(ws_root).build_protocol(proto_dir)["files"] == 2

        self._mark(tmp_path, ["ext", "named/x"])
        assert self._statuses(ws_root, proto_dir)["status"] == "fresh"
        assert self._builder(ws_root).build_protocol(proto_dir)["files"] == 2

        self._mark(tmp_path, ["ext", "named/x", f"{self.QUIC}/x"])
        status = self._statuses(ws_root, proto_dir)
        assert status["reason"].endswith(f"(excluded since: {self.QUIC}/x)")
        assert self._builder(ws_root).build_protocol(proto_dir)["files"] == 1

    @pytest.mark.parametrize("linked", [False, True])
    def test_a_folder_of_a_file_that_it_includes_counts(self, tmp_path, linked):
        """In and above it, or as a link to it.

        The protocol's folder itself can be a link to another place.
        """
        root = tmp_path / "root"
        _make_protocol_workspace(root, "udp", {"lib/udp_types.ivy": SAMPLE_IVY_TYPES})
        quic = root / self.QUIC
        if linked:
            quic.symlink_to(tmp_path / "far" / "away" / "quic", True)
            (tmp_path / "far" / "away" / "quic").mkdir(parents=True)
        ws_root, proto_dir = _make_protocol_workspace(
            root, "quic", {"test.ivy": "#lang ivy1.7\ninclude udp_types\n"}
        )
        udp = "protocol-testing/udp"
        layers = [
            {"id": "udp", "include_paths": [udp]},
            {"id": "quic", "include_paths": [self.QUIC], "depends_on": ["udp"]},
        ]
        self._mark(root, [], workspace_layers=layers)
        self._builder(ws_root).build_protocol(proto_dir)
        foreign = _read_index_json(proto_dir, "manifest.json")["foreign_files"]
        [_] = [path for path in foreign if path.endswith("/udp/lib/udp_types.ivy")]

        (root / "named").symlink_to(root / udp)
        for folder in (udp, f"{udp}/lib/deep", "named/lib", f"{self.QUIC}/x"):
            self._mark(root, [folder, f"{udp}/other"], workspace_layers=layers)
            reason = self._builder(ws_root).check_status(proto_dir)["reason"]
            assert reason.endswith(f"(excluded since: {folder})")
        self._mark(root, [f"{udp}/other", f"{udp}/li"], workspace_layers=layers)
        assert self._builder(ws_root).check_status(proto_dir)["status"] == "fresh"

    @pytest.mark.parametrize(
        "name", ["/f\0", f"{QUIC}/f\0", "\ud800", f"{QUIC}/\ud800"]
    )
    def test_a_recorded_name_that_no_disk_holds_raises_nothing(self, built, name):
        """And half of a character, which no reply can hold, is escaped."""
        ws_root, proto_dir = built
        path = os.path.join(proto_dir, ".ivy-index", "manifest.json")
        manifest = _read_index_json(proto_dir, "manifest.json")
        manifest["exclude_paths"] = [name, self.OLD]
        with open(path, "w") as f:
            json.dump(manifest, f)
        reason = self._statuses(ws_root, proto_dir).get("reason")
        in_quic = name.startswith(self.QUIC)
        assert (reason is not None) == in_quic
        named = name.replace("\ud800", "\\ud800")
        assert not in_quic or reason.endswith(f"(no longer excluded: {named})")

    def test_a_folder_that_another_protocol_excludes_counts(self, tmp_path, built):
        udp = tmp_path / "protocol-testing" / "udp"
        udp.mkdir()
        self._mark(udp, ["protocol-testing/quic/x"], workspace_root_offset="../..")
        status = self._statuses(*built)
        assert "excluded since: protocol-testing/quic/x)" in status["reason"]

    def test_a_build_of_every_protocol_builds_it_again(self, tmp_path, built):
        ws_root, proto_dir = built
        self._mark(tmp_path, ["doc"])

        [summary] = self._builder(ws_root).build_all()

        assert (summary["status"], summary["files"]) == ("ok", 2)
        assert self._statuses(ws_root, proto_dir)["status"] == "fresh"

    @pytest.fixture
    def two_built(self, tmp_path):
        """A workspace that excludes OLD, and the indexes of quic and udp.

        quic's one file lies in ``src``.
        """
        self._mark(tmp_path, [self.OLD])
        ws_root, quic = _make_protocol_workspace(
            tmp_path, "quic", {"src/test.ivy": SAMPLE_IVY_TYPES}
        )
        _make_protocol_workspace(tmp_path, "udp", {"test.ivy": SAMPLE_IVY_TYPES})
        self._builder(ws_root).build_all()
        return ws_root, quic

    @pytest.mark.parametrize(
        "layers", [None, [{"include_paths": ["x"]}]], ids=["", "faulty-layer"]
    )
    @pytest.mark.parametrize(
        "excluded",
        [QUIC, f"{QUIC}/src", None],
        ids=["the-protocol", "every-folder-with-a-file", "moved-into-an-excluded-one"],
    )
    def test_an_index_that_no_build_renews_holds_no_other_back(
        self, tmp_path, two_built, caplog, excluded, layers
    ):
        """It is not loaded, and no reader is told to build it."""
        ws_root, quic = two_built
        if excluded is None:
            os.rename(os.path.join(quic, "src"), os.path.join(quic, "old"))
        else:
            self._mark(tmp_path, [self.OLD, excluded])
        built = {s["protocol"]: s["status"] for s in self._builder(ws_root).build_all()}
        assert built == {"quic": "empty", "udp": "skipped_fresh"}
        if layers is not None:
            offset = {"workspace_root_offset": "../.."}
            self._mark(Path(quic), [], workspace_layers=layers, **offset)
        caplog.clear()

        status = self._builder(ws_root).check_status(quic)
        assert status["status"] == "stale_major"
        assert "rebuild_with" not in status
        assert [m.protocol for m in read_stored_manifests(ws_root)] == ["udp"]
        loaded = WorkspaceContext.load(ws_root)
        assert loaded.list_protocols() == ["udp"]
        merge = merge_stored_requirement_graphs(
            loaded.protocol_indexes, ws_root, lambda: True
        )
        assert (merge.used, merge.skipped) == (["udp"], [])
        assert merge.graph is not None
        assert "rebuild it with" not in caplog.text

    @pytest.mark.parametrize("closed", ["src", "src/deep", "old"])
    def test_a_closed_folder_can_hold_what_a_build_would_find(
        self, tmp_path, two_built, caplog, closed
    ):
        """So the index stays, unless a build does not look into that folder."""
        ws_root, quic = two_built
        caplog.set_level("INFO")
        os.rename(os.path.join(quic, "src"), os.path.join(quic, "old"))
        folder = Path(quic) / closed
        folder.mkdir(parents=True, exist_ok=True)
        folder.chmod(0)
        try:
            listed = [m.protocol for m in read_stored_manifests(ws_root)]
            loaded = WorkspaceContext.load(ws_root)
            merge = merge_stored_requirement_graphs(
                loaded.protocol_indexes, ws_root, lambda: True
            )
        finally:
            folder.chmod(0o755)
        kept = ["quic"] if closed != "old" else []
        assert loaded.list_protocols() == listed == [*kept, "udp"]
        assert merge.skipped == [f"{name}(stale_major)" for name in kept]
        assert ("protocol quic is not loaded" in caplog.text) == (not kept)

    def test_a_protocol_that_no_build_reads_needs_no_index(self, tmp_path):
        """The start-time read does not miss an index that no call could give."""
        ws_root, _ = _make_protocol_workspace(
            tmp_path, "quic", {"test.ivy": SAMPLE_IVY_TYPES}
        )
        assert [m.refusal for m in read_stored_manifests(ws_root)] == [NO_STORED_INDEX]
        self._mark(tmp_path, ["protocol-testing/quic"])
        assert read_stored_manifests(ws_root) == []

    def test_a_corrected_letter_case_is_not_warned_of(self, tmp_path, built, caplog):
        """Only what a marker excludes now can be missed, not what a build was given."""
        ws_root, proto_dir = built
        path = os.path.join(proto_dir, ".ivy-index", "manifest.json")
        manifest = _read_index_json(proto_dir, "manifest.json")
        manifest["exclude_paths"] = ["protocol-testing/quic/Old", "doc"]
        with open(path, "w") as f:
            json.dump(manifest, f)
        status = self._statuses(*built)
        assert "no longer excluded: protocol-testing/quic/Old)" in status["reason"]
        assert "letter case" not in caplog.text

    def test_a_faulty_marker_is_named_when_a_folder_is_not_excluded_any_more(
        self, tmp_path, built
    ):
        """It may be why; no other cause makes every index stale at once."""
        udp = tmp_path / "protocol-testing" / "udp"
        udp.mkdir()
        (udp / ".ivyworkspace").write_text("{half")
        self._mark(tmp_path, [self.OLD, "doc", f"{self.QUIC}/new"])
        assert "faulty" not in self._statuses(*built)["reason"]
        self._mark(tmp_path, ["doc"])
        assert self._statuses(*built)["reason"].endswith(
            f"(no longer excluded: {self.OLD}; faulty and excluding nothing: "
            "protocol-testing/udp/.ivyworkspace)"
        )

    @pytest.mark.parametrize(
        "fields",
        [{"workspace_root_offset": "../gone"}, {"exclude_paths": [f"{QUIC}/\ud800"]}],
        ids=["offset", "half-a-character"],
    )
    def test_a_root_marker_with_a_fault_that_costs_its_exclusions_is_named_too(
        self, tmp_path, built, fields
    ):
        self._mark(tmp_path, [self.OLD], **fields)
        assert self._statuses(*built)["reason"].endswith(
            f"(no longer excluded: {self.OLD}; faulty and excluding nothing: "
            ".ivyworkspace)"
        )

    def test_a_marker_above_the_root_is_the_roots(self, tmp_path):
        """It gives the root by its offset; every reader leaves out what it excludes."""
        ws_root, proto_dir = _make_protocol_workspace(
            tmp_path / "src",
            "quic",
            {"test.ivy": SAMPLE_IVY_TYPES, "old/gone.ivy": SAMPLE_IVY_TYPES},
        )
        self._mark(tmp_path, [self.OLD], workspace_root_offset="src")
        config = detect_ivy_workspace(str(tmp_path))
        assert os.path.samefile(config.workspace_root, ws_root)
        builder = IndexBuilder(config.workspace_root, config)
        assert builder.build_protocol(proto_dir)["files"] == 1
        assert self._statuses(ws_root, proto_dir)["status"] == "fresh"
        self._mark(tmp_path, [], workspace_root_offset="src")
        assert "no longer excluded" in self._statuses(ws_root, proto_dir)["reason"]

    @pytest.mark.parametrize("recorded", [None, 7, "doc"])
    def test_a_manifest_without_a_list_is_graded_by_its_files(self, built, recorded):
        ws_root, proto_dir = built
        path = os.path.join(proto_dir, ".ivy-index", "manifest.json")
        manifest = _read_index_json(proto_dir, "manifest.json")
        manifest["exclude_paths"] = recorded
        with open(path, "w") as f:
            json.dump(manifest, f)
        assert self._statuses(ws_root, proto_dir)["status"] == "fresh"


class TestALinksSecondNameIsNoProtocol:
    """One folder has one stored index, which serves one name.

    That is the folder's own name when it lies in ``protocol-testing/``, else the
    first link's.
    """

    @pytest.fixture
    def root_given_by(self):
        return "its marker"

    @pytest.fixture(
        params=[
            ("quic", ["zz"], "quic"),
            ("quic", ["a_first"], "quic"),
            (None, ["zz", "a_first"], "a_first"),
        ],
        ids=["link after", "link before", "two links to a folder outside"],
    )
    def named(self, tmp_path, request, root_given_by):
        """The root, the folder of the name that counts, and the other's."""
        own, links, counts = request.param
        root = tmp_path / "ws"
        files = {"test.ivy": SAMPLE_IVY_TYPES}
        protocols = root / "protocol-testing"
        _make_protocol_workspace(root, "minip", files)
        if own is None:
            _, folder = _make_protocol_workspace(tmp_path / "far", "shared", files)
        else:
            _, folder = _make_protocol_workspace(root, own, files)
        if root_given_by == "each protocol's marker":
            for each in (folder, protocols / "minip"):
                offset = {"version": 3, "workspace_root_offset": "../.."}
                Path(each, ".ivyworkspace").write_text(json.dumps(offset))
        elif root_given_by == "panther_ivy.py":
            (root / "panther_ivy.py").touch()
        elif root_given_by == "its marker":
            (root / ".ivyworkspace").write_text('{"version": 3}')
        for link in links:
            (protocols / link).symlink_to(folder)
        [other] = {own, *links} - {counts, None}
        return str(root), str(protocols / counts), str(protocols / other)

    def test_builds_of_every_protocol_settle(self, named):
        ws_root, counts, _ = named
        name = os.path.basename(counts)

        built = [
            {
                summary["protocol"]: summary["status"]
                for summary in IndexBuilder(
                    ws_root, _make_workspace_config(ws_root)
                ).build_all()
            }
            for _ in range(3)
        ]

        expected = {name: "ok", "minip": "ok"}
        fresh = dict.fromkeys(expected, "skipped_fresh")
        assert built == [expected, fresh, fresh]
        assert _read_index_json(counts, "manifest.json")["protocol"] == name
        loaded = WorkspaceContext.load(ws_root).protocol_indexes
        assert {key: index.staleness.status for key, index in loaded.items()} == (
            dict.fromkeys(expected, "fresh")
        )
        assert stored_index_faults(read_stored_manifests(ws_root)) == {}

    @pytest.mark.parametrize("built", [True, False])
    async def test_its_status_names_the_protocol_that_counts(
        self, named, built, capsys
    ):
        ws_root, counts, other = named
        if built:
            IndexBuilder(ws_root, _make_workspace_config(ws_root)).build_all()
        name, asked = os.path.basename(counts), os.path.basename(other)
        expected = {
            "protocol": asked,
            "status": "stale_major",
            "changed_files": 0,
            "total_files": 0,
            "refusal": (
                f"{asked!r} is another name for the folder of the protocol {name!r}, "
                f"and only {name!r} has a stored index"
            ),
        }

        told = await _call(ws_root, "ivy_index", protocol=asked, action="status")

        assert {key: told.get(key) for key in expected} == expected
        assert "rebuild_with" not in told
        capsys.readouterr()
        assert cli_index(["--status", other]) == 0
        assert json.loads(capsys.readouterr().out) == expected
        reports = await _call(ws_root, "ivy_index", action="status")
        named_there = [report["protocol"] for report in reports["status_reports"]]
        assert named_there == sorted([name, "minip"])

    @pytest.mark.parametrize(
        "root_given_by",
        ["its marker", "each protocol's marker", "panther_ivy.py", "nothing"],
    )
    async def test_no_build_takes_it(self, named, capsys):
        ws_root, counts, other = named
        IndexBuilder(ws_root, _make_workspace_config(ws_root)).build_all()
        manifest = Path(counts, ".ivy-index", "manifest.json")
        before = manifest.read_bytes()
        name, asked = os.path.basename(counts), os.path.basename(other)
        said = (
            f"{asked!r} is another name for the folder of the protocol {name!r}, and "
            f"only {name!r} has a stored index. No index is built for it."
        )

        reply = await _call(ws_root, "ivy_index", protocol=asked, force=True)

        assert reply["outcome"]["reason"] == "invalid_argument"
        assert reply["message"] == f"Invalid 'protocol': {said}"
        capsys.readouterr()
        assert cli_index(["--force", other]) == 1
        printed = capsys.readouterr()
        assert (printed.out, printed.err) == ("", f"Error: {said}\n")
        assert manifest.read_bytes() == before
        # The name that counts is built, through its link too.
        assert cli_index(["--force", counts]) == 0
        assert json.loads(capsys.readouterr().out)["protocol"] == name

    def test_one_warning_names_it(self, named, caplog):
        ws_root, counts, other = named

        for _ in range(3):
            assert counts in protocol_directories(ws_root)
            assert other not in protocol_directories(ws_root)

        [warning] = [r for r in caplog.records if r.levelname == "WARNING"]
        assert warning.getMessage() == (
            f"{other} is another name for the folder of the protocol "
            f"{os.path.basename(counts)}, so it is not counted as a protocol; its "
            f"files and its stored index are those of {os.path.basename(counts)}"
        )

    def test_a_link_into_a_protocols_subfolder_is_a_protocol(self, tmp_path):
        """No other name in ``protocol-testing/`` leads to that folder."""
        ws_root, folder = _make_protocol_workspace(
            tmp_path, "quic", {"part/test.ivy": SAMPLE_IVY_TYPES}
        )
        link = os.path.join(os.path.dirname(folder), "part")
        os.symlink(os.path.join(folder, "part"), link)
        os.symlink("nowhere", os.path.join(os.path.dirname(folder), "gone"))

        assert protocol_directories(ws_root) == [link, folder]
        builder = IndexBuilder(ws_root, _make_workspace_config(ws_root))
        assert "refusal" not in builder.check_status(link)


class TestTheNameIsTheFolders:
    """A protocol is named as the folder listing spells its folder.

    On a disk that ignores letter case, ``QUIC`` opens the folder ``quic``; on
    one that does not, it is a folder of its own.
    """

    def _asked_in_capitals(self, tmp_path, source=SAMPLE_IVY_TYPES):
        """The workspace, the path asked for and the name that its folder has."""
        files = {"test.ivy": source, "quic_requirements.yaml": QUIC_REQUIREMENTS}
        ws_root, proto_dir = _make_protocol_workspace(tmp_path, "quic", files)
        asked = os.path.join(os.path.dirname(proto_dir), "QUIC")
        if os.path.isdir(asked):
            return ws_root, asked, "quic"
        _make_protocol_workspace(tmp_path, "QUIC", files)
        return ws_root, asked, "QUIC"

    async def test_a_build_and_a_printed_status_take_it(self, tmp_path, capsys):
        ws_root, asked, name = self._asked_in_capitals(tmp_path)
        folder = os.path.join(os.path.dirname(asked), name)
        builder = IndexBuilder(ws_root, _make_workspace_config(ws_root))

        summary = builder.build_protocol(asked)

        assert (summary["protocol"], summary["status"]) == (name, "ok")
        assert _read_index_json(folder, "manifest.json")["protocol"] == name
        capsys.readouterr()
        for path in (asked, folder):
            assert cli_index(["--status", path]) == 0
            printed = json.loads(capsys.readouterr().out)
            assert (printed["protocol"], printed["status"]) == (name, "fresh")
        told = await _call(ws_root, "ivy_index", protocol="QUIC", action="status")
        assert (told["protocol"], told["status"]) == (name, "fresh")
        assert WorkspaceContext.load(ws_root).protocol_indexes[name] is not None

    async def test_coverage_never_calls_a_misspelt_protocol_empty(self, tmp_path):
        """No index and no scope is named QUIC, so its status is not quic's.

        Told that the index is fresh, coverage would read the scope that holds
        nothing as a protocol without requirements.
        """
        annotated = SAMPLE_IVY_MAIN.replace(
            "include types\n", SAMPLE_IVY_TYPES.partition("\n")[2]
        ).replace("require p ~= 0;", "require p ~= 0;  # [rfc9000:4.1]")
        ws_root, _, name = self._asked_in_capitals(tmp_path, annotated)
        IndexBuilder(ws_root, _make_workspace_config(ws_root)).build_all()

        listed = await _call(ws_root, "ivy_coverage", protocol=name)
        asked = await _call(ws_root, "ivy_coverage", protocol="QUIC")

        assert listed["outcome"]["status"] == "PASS", listed["outcome"]
        assert asked["outcome"]["reason"] != "empty_scope", asked["outcome"]

    async def test_the_tools_downgrade_refusal_names_the_folder(self, tmp_path):
        ws_root, asked, name = self._asked_in_capitals(tmp_path)
        folder = os.path.join(os.path.dirname(asked), name)
        os.makedirs(os.path.join(folder, ".ivy-index"))
        with open(os.path.join(folder, ".ivy-index", "manifest.json"), "w") as f:
            json.dump({"default_parse_tier": "ast"}, f)

        reply = await _call(ws_root, "ivy_index", protocol="QUIC", fast=True)

        [summary] = reply["summaries"]
        assert summary["status"] == "refused_tier_downgrade"
        assert summary["protocol"] == name
        assert f"-m ivy_lsp index {folder}" in summary["errors"][0]

    def test_a_linked_folder_keeps_the_name_of_the_link(self, tmp_path):
        ws_root, proto_dir = _make_protocol_workspace(
            tmp_path, "quic", {"test.ivy": SAMPLE_IVY_TYPES}
        )
        link = os.path.join(os.path.dirname(proto_dir), "alias")
        os.symlink(proto_dir, link)
        builder = IndexBuilder(ws_root, _make_workspace_config(ws_root))

        assert builder.check_status(link)["protocol"] == "alias"
        assert builder.build_protocol(link)["protocol"] == "alias"
        assert builder.check_status(proto_dir)["protocol"] == "quic"

    def test_a_link_asked_for_in_capitals_keeps_its_own_name(self, tmp_path):
        """Two links to one folder: whichever is listed first, each is its own."""
        _, proto_dir = _make_protocol_workspace(tmp_path, "quic", {})
        links = [os.path.join(os.path.dirname(proto_dir), n) for n in ("alias", "zed")]
        for link in links:
            os.symlink(proto_dir, link)

        for link in links:
            parent, name = os.path.split(link)
            asked = os.path.join(parent, name.upper())

            named = listed_protocol_dir(asked)

            assert named == (link if os.path.lexists(asked) else asked)

    def test_an_entry_that_vanishes_does_not_end_the_search(
        self, tmp_path, monkeypatch
    ):
        _, asked, name = self._asked_in_capitals(tmp_path)
        listing = os.listdir(os.path.dirname(asked))
        monkeypatch.setattr(os, "listdir", lambda _: ["vanished", *listing])

        assert os.path.basename(listed_protocol_dir(asked)) == name


# ---------------------------------------------------------------------------
# Test 9: Building with missing/broken files doesn't crash (error recovery)
# ---------------------------------------------------------------------------


class TestErrorRecovery:
    """Test that broken files don't crash the builder."""

    def test_broken_file_recovery(self, tmp_path):
        ws_root, proto_dir = _make_protocol_workspace(
            tmp_path,
            "quic",
            {
                "good.ivy": SAMPLE_IVY_TYPES,
                "broken.ivy": SAMPLE_IVY_BROKEN,
            },
        )
        config = _make_workspace_config(ws_root)
        builder = IndexBuilder(ws_root, config)

        # Should not raise
        summary = builder.build_protocol(proto_dir)
        assert summary["status"] == "ok"
        assert summary["files"] == 2

        # Both files should appear in manifest
        manifest = _read_index_json(proto_dir, "manifest.json")
        assert "good.ivy" in manifest["files"]
        assert "broken.ivy" in manifest["files"]

        # Symbols should exist for at least the good file
        symbols = _read_index_json(proto_dir, "symbols.json")
        assert "good.ivy" in symbols

    def test_unreadable_file_recovery(self, tmp_path):
        """Test that a file that becomes unreadable after discovery is handled."""
        ws_root, proto_dir = _make_protocol_workspace(
            tmp_path,
            "quic",
            {
                "readable.ivy": SAMPLE_IVY_TYPES,
            },
        )
        config = _make_workspace_config(ws_root)
        builder = IndexBuilder(ws_root, config)

        # Build should succeed even with only one file
        summary = builder.build_protocol(proto_dir)
        assert summary["status"] == "ok"


# ---------------------------------------------------------------------------
# Test 10: Test cli_index argument parsing
# ---------------------------------------------------------------------------


class TestCliIndex:
    """Test cli_index argument parsing and dispatch."""

    def test_cli_build_single_protocol(self, tmp_path, capsys, monkeypatch):
        ws_root, proto_dir = _make_protocol_workspace(
            tmp_path,
            "quic",
            {"test.ivy": SAMPLE_IVY_TYPES},
        )
        # Monkeypatch workspace detection to return our test workspace
        monkeypatch.setattr(
            "ivy_lsp.lsp.index_builder.detect_ivy_workspace",
            lambda start_dir: _make_workspace_config(ws_root),
        )

        result = cli_index([proto_dir])
        assert result == 0

        captured = capsys.readouterr()
        output = json.loads(captured.out)
        assert output["protocol"] == "quic"
        assert output["status"] in ("ok", "empty")

    def test_cli_status_flag(self, tmp_path, capsys, monkeypatch):
        ws_root, proto_dir = _make_protocol_workspace(
            tmp_path,
            "quic",
            {"test.ivy": SAMPLE_IVY_TYPES},
        )
        monkeypatch.setattr(
            "ivy_lsp.lsp.index_builder.detect_ivy_workspace",
            lambda start_dir: _make_workspace_config(ws_root),
        )

        result = cli_index([proto_dir, "--status"])
        assert result == 0

        captured = capsys.readouterr()
        output = json.loads(captured.out)
        assert output["status"] == "stale_major"  # No index built yet

    def test_cli_fast_flag(self, tmp_path, capsys, monkeypatch):
        ws_root, proto_dir = _make_protocol_workspace(
            tmp_path,
            "quic",
            {"test.ivy": SAMPLE_IVY_TYPES},
        )
        monkeypatch.setattr(
            "ivy_lsp.lsp.index_builder.detect_ivy_workspace",
            lambda start_dir: _make_workspace_config(ws_root),
        )

        result = cli_index([proto_dir, "--fast"])
        assert result == 0

        manifest = _read_index_json(proto_dir, "manifest.json")
        assert manifest["default_parse_tier"] == "lexer"

    @pytest.mark.parametrize("closed", ["", "part"])
    @pytest.mark.parametrize("whole_workspace", [True, False])
    def test_a_folder_that_could_not_be_read_ends_with_exit_code_1(
        self, tmp_path, capsys, monkeypatch, closed, whole_workspace
    ):
        ws_root, quic = _make_protocol_workspace(
            tmp_path,
            "quic",
            {"test.ivy": SAMPLE_IVY_TYPES, "part/more.ivy": SAMPLE_IVY_TYPES},
        )
        monkeypatch.chdir(ws_root)
        folder = Path(quic) / closed
        folder.chmod(0)
        try:
            code = cli_index(["--all"] if whole_workspace else [quic])
        finally:
            folder.chmod(0o755)
        summary = json.loads(capsys.readouterr().out)
        assert (code, summary["status"]) == (1, "failed")
        assert f"{folder.resolve()} cannot be read or entered" in summary["errors"][0]

    def test_a_closed_folder_is_named_without_the_mcp_extra(self, tmp_path):
        """And each protocol after it is still built."""
        ws_root, quic = _make_protocol_workspace(
            tmp_path, "quic", {"test.ivy": SAMPLE_IVY_TYPES, "part/more.ivy": ""}
        )
        later = Path(quic).with_name("tls")
        later.mkdir()
        (later / "tls.ivy").write_text(SAMPLE_IVY_TYPES)
        run = (
            "import sys; sys.modules['mcp'] = None\n"
            "from ivy_lsp.lsp.index_builder import cli_index\n"
            "sys.exit(cli_index(['--all']))"
        )
        # No variable of the session that runs the suite reaches the child.
        env = {
            name: value
            for name, value in os.environ.items()
            if not name.startswith(("COV_CORE_", "COVERAGE_", "CLAUDE", "IVY"))
        }
        env["PYTHONPATH"] = os.pathsep.join(
            path for path in (ivy_lsp_root(), env.get("PYTHONPATH")) if path
        )
        closed = Path(quic) / "part"
        closed.chmod(0)
        try:
            done = subprocess.run(
                [sys.executable, "-c", run],
                cwd=ws_root,
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
            )
        finally:
            closed.chmod(0o755)
        assert done.returncode == 1, done.stderr
        assert f"{closed.resolve()} cannot be read" in done.stdout
        assert (later / ".ivy-index/manifest.json").is_file()

    def test_cli_no_args_errors(self, capsys):
        """Calling with no args should fail."""
        with pytest.raises(SystemExit) as exc_info:
            cli_index([])
        assert exc_info.value.code != 0

    def test_cli_all_flag(self, tmp_path, capsys, monkeypatch):
        # Create workspace with protocols
        proto_dir = tmp_path / "protocol-testing" / "quic"
        proto_dir.mkdir(parents=True, exist_ok=True)
        (proto_dir / "test.ivy").write_text(SAMPLE_IVY_TYPES)

        ws_root = str(tmp_path)
        monkeypatch.setattr(
            "ivy_lsp.lsp.index_builder.detect_ivy_workspace",
            lambda start_dir: _make_workspace_config(ws_root),
        )

        result = cli_index(["--all", "--force"])
        assert result == 0


# ---------------------------------------------------------------------------
# Additional edge case tests
# ---------------------------------------------------------------------------


class TestSha256:
    """Test SHA-256 computation helper."""

    def test_file_sha256(self, tmp_path):
        test_file = tmp_path / "test.txt"
        test_file.write_text("hello world\n")

        digest = _file_sha256(str(test_file))
        assert len(digest) == 64
        assert all(c in "0123456789abcdef" for c in digest)

    def test_file_sha256_deterministic(self, tmp_path):
        test_file = tmp_path / "test.txt"
        test_file.write_text("deterministic content")

        d1 = _file_sha256(str(test_file))
        d2 = _file_sha256(str(test_file))
        assert d1 == d2


class TestTesterRoleDetection:
    """Test that tester role is detected from include closure filenames."""

    def test_server_behavior_detected(self, tmp_path):
        ws_root, proto_dir = _make_protocol_workspace(
            tmp_path,
            "quic",
            {
                "test.ivy": (
                    "#lang ivy1.7\n"
                    "include server_behavior\n"
                    "export send\n"
                    "action send(x: t)\n"
                ),
                "server_behavior.ivy": SAMPLE_IVY_SERVER_BEHAVIOR,
            },
        )
        config = _make_workspace_config(ws_root)
        builder = IndexBuilder(ws_root, config)
        builder.build_protocol(proto_dir)

        # test.ivy has exports -> it has a scope
        scope = _stored_graph(ws_root, "quic").get_test_scope("test.ivy")
        assert scope is not None
        # server_behavior -> tester is "server"
        assert scope.tester_role == "server"


class TestRequirements:
    """Test requirements.json output."""

    def test_requirements_extracted(self, tmp_path):
        ws_root, proto_dir = _make_protocol_workspace(
            tmp_path,
            "quic",
            {"main.ivy": SAMPLE_IVY_MAIN},
        )
        config = _make_workspace_config(ws_root)
        builder = IndexBuilder(ws_root, config)
        builder.build_protocol(proto_dir)

        reqs = _read_index_json(proto_dir, "requirements.json")
        assert "main.ivy" in reqs

        # SAMPLE_IVY_MAIN has "require p ~= 0;" in an after block
        main_reqs = reqs["main.ivy"]["requirements"]
        assert len(main_reqs) >= 1
        req = main_reqs[0]
        assert req["kind"] == "require"
        assert "monitor_action" in req

    def test_a_checkout_whose_path_holds_a_colon_stores_the_same_ids(self, tmp_path):
        """An id opens with its file, whose path from the protocol says no checkout."""
        source = (
            "#lang ivy1.7\nindividual n : bool\naction send\n"
            "before send {\n    require n;\n    n := false;\n}\n"
        )

        def stored(folder: str) -> tuple:
            ws_root, proto_dir = _make_protocol_workspace(
                tmp_path / folder, "quic", {"lib/a.ivy": source}
            )
            IndexBuilder(ws_root, _make_workspace_config(ws_root)).build_protocol(
                proto_dir
            )
            rows = _read_index_json(proto_dir, "requirements.json")["lib/a.ivy"]
            graph = _stored_graph(ws_root, "quic")
            return (
                [row["id"] for row in rows["requirements"]],
                set(graph.requirements),
                set(graph.edges),
                graph.write_sites,
            )

        ids, nodes, edges, write_sites = stored("a:b")

        assert ids == ["lib/a.ivy:4:0"]
        assert nodes == set(ids)
        assert {source for source, _type, _target in edges} == {*ids, "quic/send"}
        assert (ids, nodes, edges, write_sites) == stored("ab")


# A require statement whose formula spans two physical lines, the same shape as
# WRAPPED_REQUIRE_SOURCE in test_requirement_extraction_determinism.py. The
# tier stamp tells the real Ivy parser's row from a light reader's.
SAMPLE_IVY_WRAPPED_REQUIRE = """\
#lang ivy1.7

type packet
action send(p: packet)

export send

after send {
    require p ~=
        0;
}
"""

# Self-contained (no include, unlike SAMPLE_IVY_MAIN) so Tier 1 always
# succeeds regardless of workspace layout. Uses the "export action name(...)
# = {...}" inline form (not a bare "export name") because that is the
# concrete case where the AST and light-mode (regex/lexer) export
# extractors diverge: the light EXPORT_RE pattern
# "(?:action\\s+)?export\\s+([\\w.]+)" expects an optional "action" BEFORE
# "export", so on "export action send(...)" it captures the literal word
# "action" instead of the exported name "send". The AST walk in
# extract_exports_imports_full does not have this bug.
SAMPLE_IVY_EXPORT_IMPORT_SELF_CONTAINED = """\
#lang ivy1.7

type packet
action recv(p: packet)

export action send(p: packet) = {
}

import recv
"""


class TestParserCapabilityInIndex:
    """Task 6: the index writer is AST-grade when Tier 1 is available."""

    def test_ast_tier_requirements_on_full_build(self, tmp_path):
        ws_root, proto_dir = _make_protocol_workspace(
            tmp_path,
            "quic",
            {"main.ivy": SAMPLE_IVY_WRAPPED_REQUIRE},
        )
        config = _make_workspace_config(ws_root)
        builder = IndexBuilder(ws_root, config)  # fast=False (default)
        builder.build_protocol(proto_dir)

        reqs = _read_index_json(proto_dir, "requirements.json")
        main_reqs = reqs["main.ivy"]["requirements"]
        assert len(main_reqs) >= 1
        assert {r["extraction_tier"] for r in main_reqs} == {"ast"}

    def test_non_ast_tier_requirements_on_fast_build(self, tmp_path):
        ws_root, proto_dir = _make_protocol_workspace(
            tmp_path,
            "quic",
            {"main.ivy": SAMPLE_IVY_MAIN},
        )
        config = _make_workspace_config(ws_root)
        builder = IndexBuilder(ws_root, config, fast=True)
        builder.build_protocol(proto_dir)

        reqs = _read_index_json(proto_dir, "requirements.json")
        main_reqs = reqs["main.ivy"]["requirements"]
        assert len(main_reqs) >= 1
        for r in main_reqs:
            assert r["extraction_tier"] != "ast"
            assert r["extraction_tier"] != ""

    def test_manifest_records_tier1_available(self, tmp_path):
        ws_root, proto_dir = _make_protocol_workspace(
            tmp_path,
            "quic",
            {"main.ivy": SAMPLE_IVY_MAIN},
        )
        config = _make_workspace_config(ws_root)
        builder = IndexBuilder(ws_root, config)
        builder.build_protocol(proto_dir)

        manifest = _read_index_json(proto_dir, "manifest.json")
        assert "default_parse_tier" in manifest
        assert manifest["tier1_available"] is True

    def test_manifest_tier1_available_independent_of_fast_flag(self, tmp_path):
        # tier1_available is capability (ivy importable), default_parse_tier
        # is policy (the fast flag); fast=True must not fold the two
        # together -- capability stays True even though policy picks lexer.
        ws_root, proto_dir = _make_protocol_workspace(
            tmp_path,
            "quic",
            {"main.ivy": SAMPLE_IVY_MAIN},
        )
        config = _make_workspace_config(ws_root)
        builder = IndexBuilder(ws_root, config, fast=True)
        builder.build_protocol(proto_dir)

        manifest = _read_index_json(proto_dir, "manifest.json")
        assert manifest["tier1_available"] is True
        assert manifest["default_parse_tier"] == TIER_LEXER


class TestExports:
    """Test exports.json output."""

    def test_exports_extracted(self, tmp_path):
        ws_root, proto_dir = _make_protocol_workspace(
            tmp_path,
            "quic",
            {"main.ivy": SAMPLE_IVY_MAIN},
        )
        config = _make_workspace_config(ws_root)
        builder = IndexBuilder(ws_root, config)
        builder.build_protocol(proto_dir)

        exports = _read_index_json(proto_dir, "exports.json")
        assert "main.ivy" in exports

        main_exports = exports["main.ivy"]
        assert "send" in main_exports.get("exports", [])
        assert "recv" in main_exports.get("imports", [])


class TestExportsUseAstWhenAvailable:
    """F7(a): exports are AST-grade when Tier 1 succeeded.

    index_builder.py used to call extract_exports_imports_light
    unconditionally, even when result.ast was populated, so one artifact
    carried AST-grade requirements alongside lexer-grade exports.
    """

    def test_ast_grade_exports_match_full_extractor(self, tmp_path):
        ws_root, proto_dir = _make_protocol_workspace(
            tmp_path,
            "quic",
            {"main.ivy": SAMPLE_IVY_EXPORT_IMPORT_SELF_CONTAINED},
        )
        config = _make_workspace_config(ws_root)
        builder = IndexBuilder(ws_root, config)  # fast=False (default)
        builder.build_protocol(proto_dir)

        exports = _read_index_json(proto_dir, "exports.json")
        main_exports = exports["main.ivy"]

        from ivy_lsp.core.analysis.requirement_extractor import (
            extract_exports_imports_full,
        )
        from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

        main_path = os.path.join(proto_dir, "main.ivy")
        parsed = IvyParserWrapper().parse(
            SAMPLE_IVY_EXPORT_IMPORT_SELF_CONTAINED, filename=main_path
        )
        assert (
            parsed.success and parsed.ast is not None
        ), "fixture must parse at Tier 1 for this test to be meaningful"

        expected = extract_exports_imports_full(
            parsed.ast, main_path, SAMPLE_IVY_EXPORT_IMPORT_SELF_CONTAINED
        ).to_dict()
        assert main_exports == {**expected, "file": "main.ivy"}


_BASE_TEST = "quic_tests/server_tests/quic_server_test.ivy"
_STREAM_TEST = "quic_tests/server_tests/quic_server_test_stream.ivy"

_BASE_TEST_SOURCE = """\
#lang ivy1.7

type packet

export action send(p: packet) = {
}

import action recv(p: packet)
"""

# The shape of the stream test: nothing of its own but an include of a test
# whose exports it runs.
_STREAM_TEST_SOURCE = """\
#lang ivy1.7

include quic_server_test
"""

_OWN_EXPORT_SOURCE = """\
#lang ivy1.7

include quic_server_test

export action close(p: packet) = {
}
"""


def _row_fields(row):
    return {k: row[k] for k in ("exports", "imports", "export_lines", "import_lines")}


class TestStoredRowsHoldTheFilesOwnDeclarations:
    """exports.json lists, for each file, only what that file declares."""

    def test_a_test_that_only_includes_another_has_an_empty_row(self, tmp_path):
        ws_root, proto_dir = _make_protocol_workspace(
            tmp_path,
            "quic",
            {_BASE_TEST: _BASE_TEST_SOURCE, _STREAM_TEST: _STREAM_TEST_SOURCE},
        )
        IndexBuilder(ws_root, _make_workspace_config(ws_root)).build_protocol(proto_dir)

        exports = _read_index_json(proto_dir, "exports.json")
        assert _row_fields(exports[_STREAM_TEST]) == {
            "exports": [],
            "imports": [],
            "export_lines": {},
            "import_lines": {},
        }
        assert exports[_BASE_TEST]["exports"] == ["send"]
        assert exports[_BASE_TEST]["imports"] == ["recv"]

        manifest = _read_index_json(proto_dir, "manifest.json")
        assert manifest["version"] == INDEX_FORMAT_VERSION

    def test_the_included_tests_actions_still_reach_the_stream_scope(self, tmp_path):
        ws_root, proto_dir = _make_protocol_workspace(
            tmp_path,
            "quic",
            {_BASE_TEST: _BASE_TEST_SOURCE, _STREAM_TEST: _STREAM_TEST_SOURCE},
        )
        IndexBuilder(ws_root, _make_workspace_config(ws_root)).build_protocol(proto_dir)

        stream = _stored_graph(ws_root, "quic").get_test_scope(_STREAM_TEST)
        assert stream is not None
        assert stream.kind == "entry_point"
        assert stream.exported_actions == {"send"}
        assert stream.imported_actions == {"recv"}

    def test_rows_are_the_same_under_a_symlinked_workspace_root(self, tmp_path):
        real = tmp_path / "real"
        real.mkdir()
        _make_protocol_workspace(
            real,
            "quic",
            {_BASE_TEST: _BASE_TEST_SOURCE, _STREAM_TEST: _OWN_EXPORT_SOURCE},
        )
        link = tmp_path / "link"
        link.symlink_to(real, target_is_directory=True)
        ws_root = str(link)
        proto_dir = os.path.join(ws_root, "protocol-testing", "quic")

        IndexBuilder(ws_root, _make_workspace_config(ws_root)).build_protocol(proto_dir)

        exports = _read_index_json(proto_dir, "exports.json")
        assert exports[_STREAM_TEST]["exports"] == ["close"]
        assert exports[_STREAM_TEST]["imports"] == []
        assert exports[_BASE_TEST]["exports"] == ["send"]
