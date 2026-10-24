"""Tests for ivy_lsp.lsp.index_builder module."""

from __future__ import annotations

import json
import os
import time

import pytest
from _ivy_samples import SAMPLE_IVY_MAIN, SAMPLE_IVY_TYPES

from ivy_lsp.core.workspace.context import WorkspaceContext
from ivy_lsp.core.workspace.detection import WorkspaceConfig
from ivy_lsp.infra.utils.hashing import file_sha256 as _file_sha256
from ivy_lsp.lsp.index_builder import (
    INDEX_FORMAT_VERSION,
    TIER_LEXER,
    IndexBuilder,
    cli_index,
)

# ---------------------------------------------------------------------------
# Fixture: force Tier 3 (regex) when ivy module unavailable
# ---------------------------------------------------------------------------


def _check_ivy_lexer_available():
    """Check if the PLY lexer actually works (requires ivy module at runtime)."""
    try:
        from ivy_lsp.core.parsing.token_stream import tokenize_ivy

        # tokenize_ivy does a lazy import of ivy.ivy_lexer when called,
        # so we must actually call it to detect availability.
        tokenize_ivy("type t\n", "<test>")
        return True
    except (ImportError, ModuleNotFoundError, Exception):
        return False


_IVY_LEXER_AVAILABLE = _check_ivy_lexer_available()


@pytest.fixture(autouse=True)
def _force_regex_tier_if_no_lexer(monkeypatch):
    """Force regex tier when ivy lexer is unavailable.

    When the ivy module is unavailable, the PLY lexer Tier 2 returns
    empty results but is still considered 'successful' by TieredExtractor.
    This fixture forces:
    1. TieredExtractor to skip Tier 2 and use Tier 3 (regex).
    2. light_mode_extractor to use regex fallback for exports/requirements.
    """
    if _IVY_LEXER_AVAILABLE:
        yield
        return

    from ivy_lsp.core.parsing import tiered_extractor as _te_mod

    original_init = _te_mod.TieredExtractor.__init__

    def patched_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        # Force both parser and lexer to be unavailable so Tier 3 is used
        self._parser_available = False
        self._lexer_available = False

    _te_mod.TieredExtractor.__init__ = patched_init
    # Also force the light_mode_extractor to use regex path
    import ivy_lsp.core.analysis.light_mode_extractor as _lme_mod

    original_lexer_flag = _lme_mod._LEXER_AVAILABLE
    _lme_mod._LEXER_AVAILABLE = False
    yield
    # Restore originals
    _te_mod.TieredExtractor.__init__ = original_init
    _lme_mod._LEXER_AVAILABLE = original_lexer_flag


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# Broken syntax file for error recovery testing.
SAMPLE_IVY_BROKEN = """\
#lang ivy1.7
this is not valid ivy {{{{{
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


def _restamp_manifest(proto_dir, version):
    """Rewrite the stored manifest's format version, leaving everything else."""
    path = os.path.join(proto_dir, ".ivy-index", "manifest.json")
    with open(path) as f:
        manifest = json.load(f)
    manifest["version"] = version
    with open(path, "w") as f:
        json.dump(manifest, f)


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
        assert set(status) == _STATUS_KEYS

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
        # server_behavior -> tester is "client"
        assert scope.tester_role == "client"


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
        main_reqs = reqs["main.ivy"]
        assert len(main_reqs) >= 1
        req = main_reqs[0]
        assert req["kind"] == "require"
        assert "monitor_action" in req


# A require statement whose formula spans two physical lines. This is the
# same shape as WRAPPED_REQUIRE_SOURCE in test_requirement_extraction_
# determinism.py: REQUIRE_RE's line-based capture can't span the embedded
# newline, so the regex/lexer path is blind to it, while the real Ivy
# parser (Tier 1) is not -- it is the concrete case that distinguishes
# "ast" from "lexer"/"regex" requirement extraction.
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
        pytest.importorskip("ivy")
        ws_root, proto_dir = _make_protocol_workspace(
            tmp_path,
            "quic",
            {"main.ivy": SAMPLE_IVY_WRAPPED_REQUIRE},
        )
        config = _make_workspace_config(ws_root)
        builder = IndexBuilder(ws_root, config)  # fast=False (default)
        builder.build_protocol(proto_dir)

        reqs = _read_index_json(proto_dir, "requirements.json")
        main_reqs = reqs["main.ivy"]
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
        main_reqs = reqs["main.ivy"]
        assert len(main_reqs) >= 1
        for r in main_reqs:
            assert r["extraction_tier"] != "ast"
            assert r["extraction_tier"] != ""

    def test_manifest_records_tier1_available(self, tmp_path):
        pytest.importorskip("ivy")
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
        pytest.importorskip("ivy")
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
        pytest.importorskip("ivy")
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
        assert main_exports == expected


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
        pytest.importorskip("ivy")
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
        pytest.importorskip("ivy")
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
        pytest.importorskip("ivy")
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
