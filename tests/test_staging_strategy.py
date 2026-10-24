"""Tests for FlatStagingStrategy and StagingResult."""

import os

import pytest

from ivy_lsp.core.staging.flat import FlatStagingStrategy, StagingResult


class TestStagingResult:
    def test_create(self):
        result = StagingResult(
            staging_dir="/tmp/staging",
            staged_files={"types.ivy": "/ws/types.ivy"},
            collision_map={"frame.ivy": ["/ws/a/frame.ivy", "/ws/b/frame.ivy"]},
        )
        assert result.staging_dir == "/tmp/staging"
        assert result.staged_files["types.ivy"] == "/ws/types.ivy"
        assert len(result.collision_map) == 1


class TestFlatStagingStrategy:
    @pytest.fixture
    def workspace(self, tmp_path):
        """Create a workspace with .ivy files."""
        (tmp_path / "types.ivy").write_text("#lang ivy1.7\ntype t\n")
        (tmp_path / "frame.ivy").write_text("#lang ivy1.7\ntype frame\n")
        (tmp_path / "sub").mkdir()
        (tmp_path / "sub" / "conn.ivy").write_text("#lang ivy1.7\ntype conn\n")
        return tmp_path

    @pytest.fixture
    def workspace_with_collisions(self, tmp_path):
        """Workspace where two dirs have files with the same basename."""
        (tmp_path / "proto_a").mkdir()
        (tmp_path / "proto_a" / "types.ivy").write_text("# proto_a types\n")
        (tmp_path / "proto_b").mkdir()
        (tmp_path / "proto_b" / "types.ivy").write_text("# proto_b types\n")
        (tmp_path / "proto_a" / "unique_a.ivy").write_text("# unique_a\n")
        return tmp_path

    def test_prepare_creates_staging_dir(self, workspace):
        strategy = FlatStagingStrategy()
        source_files = [
            str(workspace / "types.ivy"),
            str(workspace / "frame.ivy"),
            str(workspace / "sub" / "conn.ivy"),
        ]
        result = strategy.prepare(source_files, str(workspace))
        assert result.staging_dir is not None
        assert os.path.isdir(result.staging_dir)
        strategy.cleanup()

    def test_prepare_creates_symlinks(self, workspace):
        strategy = FlatStagingStrategy()
        source_files = [
            str(workspace / "types.ivy"),
            str(workspace / "frame.ivy"),
        ]
        result = strategy.prepare(source_files, str(workspace))
        assert os.path.islink(os.path.join(result.staging_dir, "types.ivy"))
        assert os.path.islink(os.path.join(result.staging_dir, "frame.ivy"))
        assert result.staged_files["types.ivy"] == str(workspace / "types.ivy")
        strategy.cleanup()

    def test_prepare_detects_collisions(self, workspace_with_collisions):
        ws = workspace_with_collisions
        strategy = FlatStagingStrategy()
        source_files = [
            str(ws / "proto_a" / "types.ivy"),
            str(ws / "proto_b" / "types.ivy"),
            str(ws / "proto_a" / "unique_a.ivy"),
        ]
        result = strategy.prepare(source_files, str(ws))
        assert "types.ivy" in result.collision_map
        assert len(result.collision_map["types.ivy"]) == 2
        # First sorted path wins
        assert result.staged_files["types.ivy"] == str(ws / "proto_a" / "types.ivy")
        strategy.cleanup()

    def test_resolve_finds_staged_file(self, workspace):
        strategy = FlatStagingStrategy()
        source_files = [str(workspace / "types.ivy")]
        strategy.prepare(source_files, str(workspace))
        resolved = strategy.resolve("types", str(workspace / "frame.ivy"))
        assert resolved is not None
        assert resolved.endswith("types.ivy")
        strategy.cleanup()

    def test_resolve_returns_none_for_unknown(self, workspace):
        strategy = FlatStagingStrategy()
        source_files = [str(workspace / "types.ivy")]
        strategy.prepare(source_files, str(workspace))
        assert strategy.resolve("nonexistent", str(workspace / "frame.ivy")) is None
        strategy.cleanup()

    def test_is_active(self, workspace):
        strategy = FlatStagingStrategy()
        assert not strategy.is_active
        strategy.prepare([str(workspace / "types.ivy")], str(workspace))
        assert strategy.is_active
        strategy.cleanup()
        assert not strategy.is_active

    def test_cleanup_removes_dir(self, workspace):
        strategy = FlatStagingStrategy()
        result = strategy.prepare([str(workspace / "types.ivy")], str(workspace))
        staging_dir = result.staging_dir
        strategy.cleanup()
        assert not os.path.exists(staging_dir)

    def test_prepare_empty_file_list(self, workspace):
        strategy = FlatStagingStrategy()
        result = strategy.prepare([], str(workspace))
        assert result.staging_dir is not None
        assert result.staged_files == {}
        assert result.collision_map == {}
        strategy.cleanup()

    def test_prepare_no_collisions(self, workspace):
        strategy = FlatStagingStrategy()
        source_files = [
            str(workspace / "types.ivy"),
            str(workspace / "frame.ivy"),
        ]
        result = strategy.prepare(source_files, str(workspace))
        assert result.collision_map == {}
        strategy.cleanup()


class TestStagingDirRegistry:
    """The registry the drain empties: add, discard, drain, membership."""

    def test_drain_removes_every_added_directory_and_is_idempotent(
        self, tmp_path, caplog
    ):
        from ivy_lsp.core.staging.flat import StagingDirRegistry

        registry = StagingDirRegistry()
        first, second = tmp_path / "first", tmp_path / "second"
        first.mkdir()
        second.mkdir()
        gone = str(tmp_path / "already-gone")
        for path in (str(first), str(second), gone):
            registry.add(path)
        caplog.set_level("DEBUG")

        registry.drain()
        registry.drain()

        assert not first.exists()
        assert not second.exists()
        assert all(p not in registry for p in (str(first), str(second), gone))
        assert caplog.records == []

    def test_a_discarded_directory_is_left_by_the_drain(self, tmp_path):
        from ivy_lsp.core.staging.flat import StagingDirRegistry

        registry = StagingDirRegistry()
        kept = tmp_path / "kept"
        kept.mkdir()
        registry.add(str(kept))

        registry.discard(str(kept))
        registry.drain()

        assert str(kept) not in registry
        assert kept.is_dir()

    def test_drain_staging_dirs_drains_the_public_instance(self, tmp_path, monkeypatch):
        import ivy_lsp.core.staging.flat as flat

        registry = flat.StagingDirRegistry()
        monkeypatch.setattr(flat, "staging_dirs", registry)
        staging = tmp_path / "staging"
        staging.mkdir()
        registry.add(str(staging))

        flat.drain_staging_dirs()

        assert not staging.exists()
        assert str(staging) not in registry


class TestStagingRegistration:
    """Every prepared flat staging directory is registered until it is removed.

    One drain removes them all: the clean end of the Language Server calls it
    before ``os._exit``, and ``atexit`` calls it for a process that leaves
    through the interpreter. Each test swaps in an empty public registry and
    keeps its directories under ``tmp_path``.
    """

    @pytest.fixture
    def registry(self, tmp_path, monkeypatch):
        import tempfile

        import ivy_lsp.core.staging.flat as flat

        temp = tmp_path / "tmp"
        temp.mkdir()
        monkeypatch.setattr(tempfile, "tempdir", str(temp))
        registry = flat.StagingDirRegistry()
        monkeypatch.setattr(flat, "staging_dirs", registry)
        return registry

    def test_two_prepares_register_both_directories(self, registry, tmp_path):
        first = FlatStagingStrategy().prepare([], str(tmp_path)).staging_dir
        second = FlatStagingStrategy().prepare([], str(tmp_path)).staging_dir

        assert first in registry
        assert second in registry

    def test_cleanup_drops_its_own_entry(self, registry, tmp_path):
        mine = FlatStagingStrategy()
        mine_dir = mine.prepare([], str(tmp_path)).staging_dir
        other_dir = FlatStagingStrategy().prepare([], str(tmp_path)).staging_dir

        mine.cleanup()

        assert not os.path.exists(mine_dir)
        assert mine_dir not in registry
        assert other_dir in registry

    def test_a_cleanup_that_leaves_the_directory_keeps_it_registered(
        self, registry, tmp_path, monkeypatch
    ):
        import types

        import ivy_lsp.core.staging.flat as flat

        strategy = FlatStagingStrategy()
        staging = strategy.prepare([], str(tmp_path)).staging_dir
        # An rmtree that fails part way leaves the directory in place.
        monkeypatch.setattr(
            flat, "shutil", types.SimpleNamespace(rmtree=lambda *_a, **_k: None)
        )

        strategy.cleanup()

        assert os.path.isdir(staging)
        assert staging in registry

    def test_a_directory_relink_recreates_stays_registered(self, registry, tmp_path):
        import shutil

        strategy = FlatStagingStrategy()
        staging = strategy.prepare([], str(tmp_path)).staging_dir
        shutil.rmtree(staging)

        strategy.relink([], {})

        assert os.path.isdir(staging)
        assert staging in registry
        registry.drain()
        assert not os.path.exists(staging)

    def test_a_relink_after_the_drain_registers_the_directory_again(
        self, registry, tmp_path
    ):
        strategy = FlatStagingStrategy()
        staging = strategy.prepare([], str(tmp_path)).staging_dir
        registry.drain()
        assert staging not in registry

        strategy.relink([], {})

        assert os.path.isdir(staging)
        assert staging in registry


def test_a_process_leaving_through_the_interpreter_removes_its_staging(tmp_path):
    """PIN: passes before the change too; ``atexit`` still does the removal."""
    import subprocess
    import sys

    import ivy_lsp

    temp = tmp_path / "tmp"
    temp.mkdir()
    record = tmp_path / "staging-dir.txt"
    script = (
        "import sys\n"
        "from ivy_lsp.core.staging.flat import FlatStagingStrategy\n"
        "d = FlatStagingStrategy().prepare([], sys.argv[1]).staging_dir\n"
        "open(sys.argv[2], 'w').write(d)\n"
    )
    root = os.path.dirname(os.path.dirname(os.path.abspath(ivy_lsp.__file__)))
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("COV_CORE_", "COVERAGE_"))
    }
    env.update({"TMPDIR": str(temp), "PYTHONPATH": root})

    subprocess.run(
        [sys.executable, "-c", script, str(tmp_path), str(record)],
        env=env,
        check=True,
        timeout=60,
    )

    staging = record.read_text()
    assert staging.startswith(str(temp))
    assert not os.path.exists(staging)


class TestIncludeResolverIntegration:
    """Test that IncludeResolver delegates to FlatStagingStrategy."""

    def test_create_staging_populates_strategy(self, tmp_path):
        from ivy_lsp.core.indexer.include_resolver import IncludeResolver

        (tmp_path / "types.ivy").write_text("#lang ivy1.7\ntype t\n")
        resolver = IncludeResolver(str(tmp_path))
        resolver.create_staging_directory()

        # The resolver should have a staging strategy
        assert hasattr(resolver, "_staging_strategy")
        assert resolver._staging_strategy is not None
        assert resolver._staging_strategy.is_active
        resolver.cleanup_staging()

    def test_cleanup_staging_when_no_strategy(self, tmp_path):
        """Cleanup should not crash when create_staging was never called."""
        from ivy_lsp.core.indexer.include_resolver import IncludeResolver

        resolver = IncludeResolver(str(tmp_path))
        resolver.cleanup_staging()  # Should not raise

    def test_delegation_collision_map_matches(self, tmp_path):
        """Behavioral equivalence: collision_map populated correctly."""
        from ivy_lsp.core.indexer.include_resolver import IncludeResolver

        (tmp_path / "proto_a").mkdir()
        (tmp_path / "proto_a" / "types.ivy").write_text("# a\n")
        (tmp_path / "proto_b").mkdir()
        (tmp_path / "proto_b" / "types.ivy").write_text("# b\n")
        (tmp_path / "proto_a" / "unique.ivy").write_text("# u\n")

        resolver = IncludeResolver(str(tmp_path))
        resolver.create_staging_directory()

        assert "types.ivy" in resolver._collision_map
        assert len(resolver._collision_map["types.ivy"]) == 2
        assert "unique.ivy" not in resolver._collision_map
        resolver.cleanup_staging()

    def test_resolve_still_works_after_injection(self, tmp_path):
        from ivy_lsp.core.indexer.include_resolver import IncludeResolver

        (tmp_path / "types.ivy").write_text("#lang ivy1.7\ntype t\n")
        (tmp_path / "main.ivy").write_text("#lang ivy1.7\ninclude types\n")
        resolver = IncludeResolver(str(tmp_path))
        resolver.create_staging_directory()

        resolved = resolver.resolve("types", str(tmp_path / "main.ivy"))
        assert resolved is not None
        assert resolved.endswith("types.ivy")
        resolver.cleanup_staging()
