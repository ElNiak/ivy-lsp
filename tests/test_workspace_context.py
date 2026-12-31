"""Tests for ivy_lsp.core.workspace.context module."""

from __future__ import annotations

import builtins
import dataclasses
import io
import json
import os
import subprocess
import sys
import time

import pytest
from _protocol_tree import write_gzip_pickle

from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel
from ivy_lsp.core.semantic.model import SemanticModel
from ivy_lsp.core.semantic.nodes import TypeNode
from ivy_lsp.core.workspace.context import (
    NO_STORED_INDEX,
    ProtocolIndex,
    StalenessInfo,
    WorkspaceContext,
    _load_json,
    _load_pickle,
    read_stored_manifests,
)
from ivy_lsp.lsp.index_builder import INDEX_FORMAT_VERSION
from ivy_lsp.mcp.model_builder import stored_index_faults
from tests.helpers.mcp_child import ivy_lsp_root

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


SENTINEL_SOURCE = "_fixture_sentinel.ivy"


def _make_manifest(
    tmp_path,
    protocol,
    files_meta=None,
    with_source=True,
    version=INDEX_FORMAT_VERSION,
):
    """Create a minimal .ivy-index directory with manifest.json.

    Args:
        tmp_path: Base workspace directory.
        protocol: Protocol name (e.g. "quic").
        files_meta: Optional dict of {rel_path: {"mtime": float}} for staleness.
        with_source: Give the protocol directory one ``.ivy`` source (a sentinel
            unless the test already placed one). Pass False for a source-less
            (``empty``) protocol.
        version: The stored-index format the manifest claims. The loader
            refuses any format but the engine's own.

    Returns:
        Path to the .ivy-index directory.
    """
    proto_dir = tmp_path / "protocol-testing" / protocol
    index_dir = proto_dir / ".ivy-index"
    index_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "protocol": protocol,
        "version": version,
        "created": time.time(),
    }
    if files_meta is not None:
        manifest["files"] = files_meta

    # A directory with no .ivy source is an `empty` protocol and the loader
    # excludes it, so a fixture that should load needs one source. A source the
    # test already placed there is enough; otherwise write a sentinel. Left
    # unregistered when the caller gave files_meta (the staleness walk covers
    # manifest entries only, so counts do not move); registered with its real
    # mtime otherwise, so the fixture reads `fresh`.
    if with_source and not any(proto_dir.rglob("*.ivy")):
        sentinel = proto_dir / SENTINEL_SOURCE
        sentinel.write_text("#lang ivy1.7\n")
        if files_meta is None:
            manifest["files"] = {
                SENTINEL_SOURCE: {"mtime": os.path.getmtime(str(sentinel))}
            }

    (index_dir / "manifest.json").write_text(json.dumps(manifest))
    return index_dir


def _make_ivy_file(tmp_path, protocol, filename, content="#lang ivy1.7\ntype t\n"):
    """Create an .ivy file under protocol-testing/<protocol>/."""
    proto_dir = tmp_path / "protocol-testing" / protocol
    proto_dir.mkdir(parents=True, exist_ok=True)
    ivy_file = proto_dir / filename
    ivy_file.write_text(content)
    return ivy_file


def _make_symbols_json(index_dir, symbols_data):
    """Write a symbols.json file."""
    (index_dir / "symbols.json").write_text(json.dumps(symbols_data))


def _make_includes_json(index_dir, edges):
    """Write an includes.json file."""
    (index_dir / "includes.json").write_text(json.dumps(edges))


def _make_exports_json(index_dir, exports_data):
    """Write an exports.json file."""
    (index_dir / "exports.json").write_text(json.dumps(exports_data))


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def ws(tmp_path, monkeypatch):
    """Create a minimal workspace with a .ivyworkspace marker (v3).

    This avoids detect_ivy_workspace falling through to PANTHER heuristic
    or the fallback detector.
    """
    marker = {
        "version": 3,
        "workspace_layers": [{"id": "default", "include_paths": ["protocol-testing"]}],
    }
    (tmp_path / ".ivyworkspace").write_text(json.dumps(marker))
    # Ensure no env vars leak into detection
    monkeypatch.delenv("IVY_WORKSPACE_ROOT", raising=False)
    monkeypatch.delenv("IVY_LSP_WORKSPACE_HINT", raising=False)
    return tmp_path


# ---------------------------------------------------------------------------
# Test: Load with valid .ivy-index
# ---------------------------------------------------------------------------


class TestLoadWithValidIndex:
    """Test 1: Load with valid .ivy-index — verify protocol_indexes populated."""

    def test_load_single_protocol(self, ws):
        """A workspace with one protocol index loads correctly."""
        index_dir = _make_manifest(ws, "quic")
        _make_symbols_json(
            index_dir,
            {"quic_types.ivy": [{"name": "cid", "kind": 5, "range": [0, 0, 0, 3]}]},
        )
        _make_includes_json(index_dir, {"conn.ivy": ["quic_types.ivy"]})

        ctx = WorkspaceContext.load(str(ws))

        assert ctx.has_index()
        assert "quic" in ctx.protocol_indexes
        idx = ctx.protocol_indexes["quic"]
        assert idx.protocol == "quic"
        assert "quic_types.ivy" in idx.symbols
        assert len(idx.symbols["quic_types.ivy"]) == 1
        assert set(idx.includes.to_edges().get("conn.ivy", [])) == {"quic_types.ivy"}

    def test_load_with_exports(self, ws):
        """Exports JSON loads as ExportImportInfo objects."""
        index_dir = _make_manifest(ws, "quic")
        _make_exports_json(
            index_dir,
            {
                "test_client.ivy": {
                    "file": "test_client.ivy",
                    "exports": ["send", "recv"],
                    "imports": ["open_connection"],
                    "export_lines": {"send": 10, "recv": 20},
                    "import_lines": {"open_connection": 5},
                }
            },
        )

        ctx = WorkspaceContext.load(str(ws))
        idx = ctx.protocol_indexes["quic"]
        assert "test_client.ivy" in idx.exports
        einfo = idx.exports["test_client.ivy"]
        assert einfo.exports == ["send", "recv"]
        assert einfo.imports == ["open_connection"]


# ---------------------------------------------------------------------------
# Test: the stored-index format gate
# ---------------------------------------------------------------------------


class TestStoredIndexFormatGate:
    """An index stored in another format is never loaded."""

    OLD_FORMAT = INDEX_FORMAT_VERSION - 1

    def test_an_index_of_another_format_is_not_loaded(self, ws, caplog):
        _make_manifest(ws, "quic", version=self.OLD_FORMAT)

        with caplog.at_level("WARNING", logger="ivy_lsp.core.workspace.context"):
            ctx = WorkspaceContext.load(str(ws))

        assert "quic" not in ctx.protocol_indexes
        gate_warnings = [
            r.getMessage()
            for r in caplog.records
            if r.levelname == "WARNING" and "format version" in r.getMessage()
        ]
        assert len(gate_warnings) == 1
        message = gate_warnings[0]
        assert "quic" in message
        assert str(self.OLD_FORMAT) in message
        assert str(INDEX_FORMAT_VERSION) in message
        assert "not loaded" in message
        assert "ivy_index" in message
        assert "live scan" not in message

    def test_a_manifest_without_a_format_is_not_loaded(self, ws):
        index_dir = _make_manifest(ws, "quic")
        manifest = json.loads((index_dir / "manifest.json").read_text())
        del manifest["version"]
        (index_dir / "manifest.json").write_text(json.dumps(manifest))

        ctx = WorkspaceContext.load(str(ws))

        assert "quic" not in ctx.protocol_indexes

    def test_an_index_of_the_engines_format_loads(self, ws, caplog):
        _make_manifest(ws, "quic", version=INDEX_FORMAT_VERSION)

        with caplog.at_level("WARNING", logger="ivy_lsp.core.workspace.context"):
            ctx = WorkspaceContext.load(str(ws))

        assert "quic" in ctx.protocol_indexes
        assert not [r for r in caplog.records if "format version" in r.getMessage()]

    def test_the_gate_runs_before_any_pickle_is_read(self, ws):
        index_dir = _make_manifest(ws, "quic", version=self.OLD_FORMAT)
        pickle_path = index_dir / "requirement_graph.pickle.gz"
        pickle_path.write_bytes(b"an old format this engine cannot unpickle")

        WorkspaceContext.load(str(ws))

        assert pickle_path.read_bytes() == (
            b"an old format this engine cannot unpickle"
        )
        assert not list(index_dir.glob("*.corrupt-*"))

    def test_another_protocols_index_still_loads(self, ws):
        _make_manifest(ws, "quic", version=self.OLD_FORMAT)
        _make_manifest(ws, "apt", version=INDEX_FORMAT_VERSION)

        ctx = WorkspaceContext.load(str(ws))

        assert sorted(ctx.protocol_indexes) == ["apt"]


# ---------------------------------------------------------------------------
# Test: Load without .ivy-index
# ---------------------------------------------------------------------------


class TestLoadWithoutIndex:
    """Test 2: Load without .ivy-index — verify empty protocol_indexes."""

    def test_no_index_dirs(self, ws):
        """Workspace with no .ivy-index/ directories returns empty."""
        # Create protocol dir without .ivy-index
        (ws / "protocol-testing" / "quic").mkdir(parents=True)

        ctx = WorkspaceContext.load(str(ws))
        assert not ctx.has_index()
        assert ctx.protocol_indexes == {}
        assert ctx.list_protocols() == []

    def test_empty_workspace(self, ws):
        """Workspace with nothing returns empty indexes."""
        ctx = WorkspaceContext.load(str(ws))
        assert not ctx.has_index()


# ---------------------------------------------------------------------------
# Test: Staleness detection
# ---------------------------------------------------------------------------


class TestStalenessDetection:
    """Test 3: Staleness detection — fresh, stale_minor, stale_major."""

    def test_fresh_index(self, ws):
        """All mtimes match -> fresh."""
        ivy_file = _make_ivy_file(ws, "quic", "types.ivy")
        actual_mtime = os.path.getmtime(str(ivy_file))

        _make_manifest(
            ws,
            "quic",
            files_meta={
                "types.ivy": {"mtime": actual_mtime},
            },
        )

        ctx = WorkspaceContext.load(str(ws))
        idx = ctx.protocol_indexes["quic"]
        assert idx.staleness.status == "fresh"
        assert idx.staleness.changed_files == 0
        assert idx.staleness.total_files == 1

    def test_stale_minor(self, ws):
        """<10% files changed -> stale_minor."""
        # Create 20 files, change 1 (5% changed)
        files_meta = {}
        for i in range(20):
            f = _make_ivy_file(ws, "quic", f"file_{i}.ivy")
            actual_mtime = os.path.getmtime(str(f))
            if i == 0:
                # Mismatched mtime for file_0
                files_meta[f"file_{i}.ivy"] = {"mtime": actual_mtime - 100}
            else:
                files_meta[f"file_{i}.ivy"] = {"mtime": actual_mtime}

        _make_manifest(ws, "quic", files_meta=files_meta)

        ctx = WorkspaceContext.load(str(ws))
        idx = ctx.protocol_indexes["quic"]
        assert idx.staleness.status == "stale_minor"
        assert idx.staleness.changed_files == 1
        assert idx.staleness.total_files == 20

    def test_stale_major(self, ws):
        """>10% files changed -> stale_major."""
        # Create 5 files, change 2 (40% changed)
        files_meta = {}
        for i in range(5):
            f = _make_ivy_file(ws, "quic", f"file_{i}.ivy")
            actual_mtime = os.path.getmtime(str(f))
            if i < 2:
                files_meta[f"file_{i}.ivy"] = {"mtime": actual_mtime - 100}
            else:
                files_meta[f"file_{i}.ivy"] = {"mtime": actual_mtime}

        _make_manifest(ws, "quic", files_meta=files_meta)

        ctx = WorkspaceContext.load(str(ws))
        idx = ctx.protocol_indexes["quic"]
        assert idx.staleness.status == "stale_major"
        assert idx.staleness.changed_files == 2

    def test_stale_major_no_files_key(self, ws):
        """A manifest describing none of the sources that exist -> stale_major."""
        _make_ivy_file(ws, "quic", "types.ivy")
        _make_manifest(ws, "quic")  # No files_meta

        ctx = WorkspaceContext.load(str(ws))
        idx = ctx.protocol_indexes["quic"]
        assert idx.staleness.status == "stale_major"

    def test_empty_manifest_is_empty_when_there_are_no_sources(self, ws):
        """A protocol with no .ivy files is `empty`, and never enters the index map.

        `patterns` holds zero .ivy files, so its manifest is legitimately
        empty -- yet an unconditional stale_major made it permanently stale.
        build_mcp_model() accepts the offline index only when NOTHING was
        skipped, so that one protocol forced a full 644-file rebuild of the
        semantic model on every attempt, which timed out at 600s. `fresh` hid
        it as a protocol with nothing to be stale against; `empty` names it and
        the loader leaves it out (Engine Landing ticket 49, rulings 2 and 6).
        """
        _make_manifest(ws, "quic", with_source=False)  # no .ivy files on disk

        info = WorkspaceContext._check_staleness(
            {"version": 1, "files": {}}, str(ws / "protocol-testing" / "quic")
        )
        assert info.status == "empty"
        assert info.total_files == 0

        ctx = WorkspaceContext.load(str(ws))
        assert "quic" not in ctx.protocol_indexes

    def test_stale_deleted_file(self, ws):
        """File in manifest but deleted from disk -> counted as changed."""
        _make_manifest(
            ws,
            "quic",
            files_meta={
                "deleted.ivy": {"mtime": 1000.0},
                "existing.ivy": {"mtime": 1000.0},
            },
        )
        # Create only existing.ivy with matching mtime
        f = _make_ivy_file(ws, "quic", "existing.ivy")
        os.utime(str(f), (1000.0, 1000.0))

        ctx = WorkspaceContext.load(str(ws))
        idx = ctx.protocol_indexes["quic"]
        # deleted.ivy is missing -> 1 changed out of 2 -> 50% -> stale_major
        assert idx.staleness.status == "stale_major"
        assert idx.staleness.changed_files == 1


# ---------------------------------------------------------------------------
# Test: Corrupt JSON recovery
# ---------------------------------------------------------------------------


class TestCorruptJsonRecovery:
    """Test 4: Corrupt JSON recovery — log warning, skip, don't crash."""

    def test_corrupt_manifest_skips_protocol(self, ws):
        """Corrupt manifest.json -> protocol skipped entirely."""
        proto_dir = ws / "protocol-testing" / "quic"
        index_dir = proto_dir / ".ivy-index"
        index_dir.mkdir(parents=True)
        (index_dir / "manifest.json").write_text("not valid json {{{")

        ctx = WorkspaceContext.load(str(ws))
        assert not ctx.has_index()
        assert "quic" not in ctx.protocol_indexes

    def test_corrupt_symbols_uses_empty(self, ws):
        """Corrupt symbols.json -> empty symbols dict, protocol still loads."""
        index_dir = _make_manifest(ws, "quic")
        (index_dir / "symbols.json").write_text("broken[[[")

        ctx = WorkspaceContext.load(str(ws))
        assert ctx.has_index()
        idx = ctx.protocol_indexes["quic"]
        assert idx.symbols == {}

    def test_corrupt_includes_uses_empty_graph(self, ws):
        """Corrupt includes.json -> empty IncludeGraph, protocol still loads."""
        index_dir = _make_manifest(ws, "quic")
        (index_dir / "includes.json").write_text("{bad json")

        ctx = WorkspaceContext.load(str(ws))
        idx = ctx.protocol_indexes["quic"]
        assert idx.includes.to_edges() == {}

    def test_corrupt_exports_skips_entries(self, ws):
        """Corrupt export entries are skipped, valid ones load."""
        index_dir = _make_manifest(ws, "quic")
        _make_exports_json(
            index_dir,
            {
                "good.ivy": {
                    "file": "good.ivy",
                    "exports": ["send"],
                    "imports": [],
                },
                "bad.ivy": "not a dict",  # will fail from_dict
            },
        )

        ctx = WorkspaceContext.load(str(ws))
        idx = ctx.protocol_indexes["quic"]
        assert "good.ivy" in idx.exports
        # "bad.ivy" is a string, not a dict -> from_dict raises -> skipped
        assert "bad.ivy" not in idx.exports

    def test_a_load_never_opens_a_scopes_folder(self, ws, monkeypatch, caplog):
        """A ``scopes/`` folder an older build left is never listed or read.

        A test's scope is read from the stored requirement graph alone, so a
        load touches none of the folder's files, valid or corrupt.
        """
        index_dir = _make_manifest(ws, "quic")
        scopes_dir = index_dir / "scopes"
        scopes_dir.mkdir()
        (scopes_dir / "_meta.json").write_text("[corrupt")
        (scopes_dir / "bad_test.json").write_text("{corrupt}")
        (scopes_dir / "good_test.json").write_text(
            json.dumps({"test": "good_test", "entry_file": "tests/good_test.ivy"})
        )
        under = os.path.realpath(str(scopes_dir))
        touched = []

        # Every route to a file's bytes or a folder's entries: the builtin open,
        # the one pathlib calls, and the listings glob and pathlib walk with.
        def spy(real):
            def call(*args, **kwargs):
                if args and isinstance(args[0], (str, os.PathLike)):
                    if os.path.realpath(os.fspath(args[0])).startswith(under):
                        touched.append(os.fspath(args[0]))
                return real(*args, **kwargs)

            return call

        monkeypatch.setattr(builtins, "open", spy(builtins.open))
        monkeypatch.setattr(io, "open", spy(io.open))
        monkeypatch.setattr(os, "listdir", spy(os.listdir))
        monkeypatch.setattr(os, "scandir", spy(os.scandir))

        with caplog.at_level("WARNING", logger="ivy_lsp"):
            ctx = WorkspaceContext.load(str(ws))

        assert "quic" in ctx.protocol_indexes
        assert touched == []
        assert not [r for r in caplog.records if under in r.getMessage()]
        assert "scopes" not in {f.name for f in dataclasses.fields(ProtocolIndex)}


# ---------------------------------------------------------------------------
# Test: Corrupt pickle recovery
# ---------------------------------------------------------------------------


class TestCorruptPickleRecovery:
    """Test 5: Corrupt pickle -> semantic_model=None, JSON still loads."""

    def test_corrupt_pickle_yields_none(self, ws):
        """Corrupt pickle.gz -> field is None, protocol still loads."""
        index_dir = _make_manifest(ws, "quic")
        _make_symbols_json(index_dir, {"types.ivy": []})

        # Write garbage to the pickle files
        (index_dir / "semantic_model.pickle.gz").write_bytes(b"not a pickle")
        (index_dir / "requirement_graph.pickle.gz").write_bytes(b"also garbage")

        ctx = WorkspaceContext.load(str(ws))
        idx = ctx.protocol_indexes["quic"]
        assert idx.semantic_model is None
        assert idx.requirement_graph is None
        # JSON artifacts still loaded
        assert "types.ivy" in idx.symbols

    def test_valid_pickle_loads(self, ws):
        """Valid pickle.gz loads correctly."""
        index_dir = _make_manifest(ws, "quic")
        model = SemanticModel()
        model.add_node(TypeNode("t", "t", "t", "types.ivy", 1))
        write_gzip_pickle(index_dir / "semantic_model.pickle.gz", model)

        ctx = WorkspaceContext.load(str(ws))
        idx = ctx.protocol_indexes["quic"]
        assert idx.semantic_model.get_node("t") == model.get_node("t") is not None

    def test_missing_pickle_is_none(self, ws):
        """Missing pickle file -> field is None (not an error)."""
        _make_manifest(ws, "quic")

        ctx = WorkspaceContext.load(str(ws))
        idx = ctx.protocol_indexes["quic"]
        assert idx.semantic_model is None
        assert idx.requirement_graph is None


# ---------------------------------------------------------------------------
# Test: Protocol isolation
# ---------------------------------------------------------------------------


class TestProtocolIsolation:
    """Test 6: Two protocols with independent indexes."""

    def test_two_protocols_independent(self, ws):
        """Each protocol has its own symbols."""
        # Protocol: quic
        quic_idx = _make_manifest(ws, "quic")
        _make_symbols_json(
            quic_idx,
            {"quic_types.ivy": [{"name": "cid", "kind": 5, "range": [0, 0, 0, 3]}]},
        )

        # Protocol: apt
        apt_idx = _make_manifest(ws, "apt")
        _make_symbols_json(
            apt_idx,
            {"apt_types.ivy": [{"name": "pkt", "kind": 5, "range": [0, 0, 0, 3]}]},
        )

        ctx = WorkspaceContext.load(str(ws))
        assert sorted(ctx.list_protocols()) == ["apt", "quic"]

        # Verify isolation
        quic = ctx.protocol_indexes["quic"]
        apt = ctx.protocol_indexes["apt"]
        assert "quic_types.ivy" in quic.symbols
        assert "quic_types.ivy" not in apt.symbols
        assert "apt_types.ivy" in apt.symbols
        assert "apt_types.ivy" not in quic.symbols


# ---------------------------------------------------------------------------
# Test: detect() classmethod
# ---------------------------------------------------------------------------


class TestDetect:
    """Test 7: detect() returns correct dict."""

    def test_detect_with_indexes(self, ws):
        """detect() returns expected dict shape with protocols."""
        ivy_file = _make_ivy_file(ws, "quic", "types.ivy")
        actual_mtime = os.path.getmtime(str(ivy_file))
        _make_manifest(
            ws,
            "quic",
            files_meta={
                "types.ivy": {"mtime": actual_mtime},
            },
        )
        # apt has a source file but a manifest that describes none of it.
        _make_ivy_file(ws, "apt", "apt_types.ivy")
        _make_manifest(ws, "apt")

        result = WorkspaceContext.detect(str(ws))

        assert result["workspace_root"] == str(ws)
        assert result["project_type"] in ("panther", "standalone", "fallback", None)
        assert "detected_by" in result
        assert sorted(result["protocols"]) == ["apt", "quic"]
        assert result["has_index"] is True
        assert result["staleness"]["quic"] == "fresh"
        assert result["staleness"]["apt"] == "stale_major"  # index describes nothing

    def test_detect_without_indexes(self, ws):
        """detect() returns empty protocols list when no indexes."""
        result = WorkspaceContext.detect(str(ws))

        assert result["has_index"] is False
        assert result["protocols"] == []
        assert result["staleness"] == {}


# ---------------------------------------------------------------------------
# Test: list_protocols()
# ---------------------------------------------------------------------------


class TestListProtocols:
    """Test 10: list_protocols() returns sorted list."""

    def test_sorted_protocols(self, ws):
        """Protocols are returned in sorted order."""
        _make_manifest(ws, "quic")
        _make_manifest(ws, "apt")
        _make_manifest(ws, "minip")

        ctx = WorkspaceContext.load(str(ws))
        assert ctx.list_protocols() == ["apt", "minip", "quic"]

    def test_empty_protocols(self, ws):
        """No protocols -> empty list."""
        ctx = WorkspaceContext.load(str(ws))
        assert ctx.list_protocols() == []


# ---------------------------------------------------------------------------
# Test: _load_json helper
# ---------------------------------------------------------------------------


class TestLoadJsonHelper:
    """Unit tests for the _load_json helper."""

    def test_valid_json(self, tmp_path):
        p = tmp_path / "data.json"
        p.write_text('{"key": "value"}')
        assert _load_json(str(p)) == {"key": "value"}

    def test_missing_file(self, tmp_path):
        assert _load_json(str(tmp_path / "nope.json")) is None

    def test_corrupt_json(self, tmp_path):
        p = tmp_path / "bad.json"
        p.write_text("{corrupt")
        assert _load_json(str(p)) is None


# ---------------------------------------------------------------------------
# Test: _load_pickle helper
# ---------------------------------------------------------------------------


class TestLoadPickleHelper:
    """Unit tests for the _load_pickle helper."""

    def test_valid_pickle(self, tmp_path):
        p = tmp_path / "obj.pickle.gz"
        write_gzip_pickle(p, ScopedRequirementModel())
        loaded = _load_pickle(str(p), "requirement_graph", "proto")
        assert isinstance(loaded, ScopedRequirementModel)

    def test_missing_pickle(self, tmp_path):
        assert _load_pickle(str(tmp_path / "nope.pickle.gz"), "test", "proto") is None

    def test_corrupt_pickle(self, tmp_path):
        p = tmp_path / "bad.pickle.gz"
        p.write_bytes(b"not a pickle")
        assert _load_pickle(str(p), "test", "proto") is None


# ---------------------------------------------------------------------------
# Test: StalenessInfo and ProtocolIndex dataclasses
# ---------------------------------------------------------------------------


class TestDataclasses:
    """Verify dataclass defaults and construction."""

    def test_staleness_info(self):
        s = StalenessInfo(status="fresh", changed_files=0, total_files=10)
        assert s.status == "fresh"
        assert s.changed_files == 0
        assert s.total_files == 10

    def test_protocol_index_defaults(self):
        idx = ProtocolIndex(
            protocol="quic",
            index_dir="/tmp/idx",
            manifest={"version": 1},
        )
        assert idx.symbols == {}
        assert idx.includes.to_edges() == {}
        assert idx.exports == {}
        assert idx.semantic_model is None
        assert idx.requirement_graph is None
        assert idx.staleness.status == "stale_major"


# ---------------------------------------------------------------------------
# Test: Per-file FileChange tracking in _check_staleness
# ---------------------------------------------------------------------------


class TestFileChangeStaleness:
    """Tests for per-file change tracking in _check_staleness."""

    def test_fresh_index_has_empty_file_changes(self, tmp_path):
        """When all mtimes match, file_changes is empty."""
        f = tmp_path / "a.ivy"
        f.write_text("#lang ivy1.7\ntype t")
        manifest = {
            "files": {
                "a.ivy": {"mtime": f.stat().st_mtime, "sha256": "abc123"},
            }
        }
        info = WorkspaceContext._check_staleness(manifest, str(tmp_path))
        assert info.status == "fresh"
        assert info.file_changes == []

    def test_modified_file_appears_in_file_changes(self, tmp_path):
        """A file with changed mtime appears with reason='modified'."""
        f = tmp_path / "a.ivy"
        f.write_text("#lang ivy1.7\ntype t")
        manifest = {
            "files": {
                "a.ivy": {"mtime": 0.0, "sha256": "abc123"},
            }
        }
        info = WorkspaceContext._check_staleness(manifest, str(tmp_path))
        assert info.changed_files == 1
        assert len(info.file_changes) == 1
        assert info.file_changes[0].rel_path == "a.ivy"
        assert info.file_changes[0].reason == "modified"
        assert info.file_changes[0].cached_sha256 == "abc123"

    def test_removed_file_appears_in_file_changes(self, tmp_path):
        """A file in manifest but missing on disk has reason='removed'."""
        manifest = {
            "files": {
                "gone.ivy": {"mtime": 100.0, "sha256": "def456"},
            }
        }
        info = WorkspaceContext._check_staleness(manifest, str(tmp_path))
        assert info.changed_files == 1
        assert len(info.file_changes) == 1
        assert info.file_changes[0].rel_path == "gone.ivy"
        assert info.file_changes[0].reason == "removed"
        assert info.file_changes[0].cached_sha256 == "def456"

    def test_missing_sha256_in_manifest_returns_none(self, tmp_path):
        """When manifest entry lacks sha256, cached_sha256 is None."""
        f = tmp_path / "a.ivy"
        f.write_text("#lang ivy1.7")
        manifest = {
            "files": {
                "a.ivy": {"mtime": 0.0},
            }
        }
        info = WorkspaceContext._check_staleness(manifest, str(tmp_path))
        assert info.file_changes[0].cached_sha256 is None


class TestAClosedFolderIsTheReason:
    """A protocol whose files a closed folder hides says which folder to open."""

    @pytest.fixture
    def folder(self, tmp_path):
        """A protocol's folder with its one source in ``src/``."""
        folder = tmp_path / "protocol-testing" / "quic"
        (folder / "src").mkdir(parents=True)
        (folder / "src" / "types.ivy").write_text("#lang ivy1.7\ntype t\n")
        return folder

    @staticmethod
    def _told(folder):
        return f"{folder} cannot be read or entered. Change its permissions."

    @pytest.mark.parametrize("closed", ["", "src"], ids=["whole", "its-folder"])
    def test_a_protocol_without_a_stored_index(self, folder, tmp_path, closed):
        """No build can give it one before the folder is open."""
        shut = folder / closed
        shut.chmod(0)
        try:
            [stored] = read_stored_manifests(str(tmp_path))
        finally:
            shut.chmod(0o755)
        assert stored.refusal == self._told(shut)
        assert stored.protocol in stored_index_faults([stored])

        [stored] = read_stored_manifests(str(tmp_path))
        assert stored.refusal == NO_STORED_INDEX

    def test_an_index_that_lists_no_file(self, folder, tmp_path, caplog):
        _make_manifest(tmp_path, "quic", files_meta={}, with_source=False)
        shut = folder / "src"
        shut.chmod(0)
        try:
            [stored] = read_stored_manifests(str(tmp_path))
            loaded = WorkspaceContext.load(str(tmp_path)).protocol_indexes["quic"]
        finally:
            shut.chmod(0o755)
        assert (stored.staleness, stored.reason) == ("stale_major", self._told(shut))
        assert loaded.staleness.reason == self._told(shut)
        told = f"protocol quic is out of date: {self._told(shut)}"
        [line] = [m for m in caplog.messages if "is out of date" in m]
        assert line.endswith(told), "no build can help before the folder is open"

        [stored] = read_stored_manifests(str(tmp_path))
        assert (stored.staleness, stored.reason) == ("stale_major", None)

    def test_a_closed_folder_that_is_excluded_is_no_reason(self, folder, tmp_path):
        """No build looks into it, so opening it would change nothing."""
        marker = {"version": 3, "exclude_paths": ["protocol-testing/quic/src"]}
        (tmp_path / ".ivyworkspace").write_text(json.dumps(marker))
        (folder / "src").chmod(0)
        try:
            assert read_stored_manifests(str(tmp_path)) == []
        finally:
            (folder / "src").chmod(0o755)

    def test_a_load_without_the_optional_mcp_package(self, folder, tmp_path):
        """The Language Server loads the indexes too, and needs no MCP package."""
        _make_manifest(tmp_path, "quic", files_meta={}, with_source=False)
        for name in ("apt", "tls"):
            _make_manifest(tmp_path, name, files_meta={"a.ivy": {}})
        script = (
            "import sys\n"
            "sys.modules['mcp'] = None\n"
            "from ivy_lsp.core.workspace.context import WorkspaceContext\n"
            "loaded = WorkspaceContext.load(sys.argv[1])\n"
            "print(sorted(loaded.protocol_indexes), loaded.indexes_loaded())\n"
            "print(loaded.protocol_indexes['quic'].staleness.reason)\n"
        )
        shut = folder / "src"
        shut.chmod(0)
        try:
            run = subprocess.run(
                [sys.executable, "-c", script, str(tmp_path)],
                capture_output=True,
                text=True,
                env={**os.environ, "PYTHONPATH": ivy_lsp_root()},
            )
        finally:
            shut.chmod(0o755)
        assert run.returncode == 0, run.stderr
        loaded, reason = run.stdout.splitlines()
        assert loaded == "['apt', 'quic', 'tls'] True"
        assert str(shut) in reason
