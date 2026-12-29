"""Tests for FileCache, the file cache held in memory."""

import time


class TestFileCacheImport:
    def test_import(self):
        from ivy_lsp.core.indexer.file_cache import CachedFile, FileCache

        assert FileCache is not None
        assert CachedFile is not None


class TestFileCachePutGet:
    def test_put_and_get_returns_cached(self, tmp_path):
        from ivy_lsp.core.indexer.file_cache import FileCache

        f = tmp_path / "a.ivy"
        f.write_text("#lang ivy1.7\ntype t\n")
        cache = FileCache()
        cache.put(str(f), result="ast_a", symbols=["sym_a"])
        entry = cache.get(str(f))
        assert entry is not None
        assert entry.parse_result == "ast_a"
        assert entry.symbols == ["sym_a"]

    def test_get_nonexistent_returns_none(self, tmp_path):
        from ivy_lsp.core.indexer.file_cache import FileCache

        cache = FileCache()
        assert cache.get(str(tmp_path / "nope.ivy")) is None


class TestFileCacheMtimeInvalidation:
    def test_stale_mtime_returns_none(self, tmp_path):
        from ivy_lsp.core.indexer.file_cache import FileCache

        f = tmp_path / "a.ivy"
        f.write_text("v1")
        cache = FileCache()
        cache.put(str(f), result="v1", symbols=[])
        assert cache.get(str(f)) is not None
        time.sleep(0.05)
        f.write_text("v2")
        assert cache.get(str(f)) is None


class TestFileCacheInvalidate:
    def test_invalidate_removes_entry(self, tmp_path):
        from ivy_lsp.core.indexer.file_cache import FileCache

        f = tmp_path / "a.ivy"
        f.write_text("v1")
        cache = FileCache()
        cache.put(str(f), result="v1", symbols=[])
        cache.invalidate(str(f))
        assert cache.get(str(f)) is None

    def test_invalidate_nonexistent_no_error(self):
        from ivy_lsp.core.indexer.file_cache import FileCache

        cache = FileCache()
        cache.invalidate("/no/such/file.ivy")


class TestFileCacheInvalidateDependents:
    def test_invalidate_cascades_to_dependents(self, tmp_path):
        from ivy_lsp.core.indexer.file_cache import FileCache
        from ivy_lsp.core.parsing.symbols import IncludeGraph

        a, b, c = (tmp_path / f for f in ("a.ivy", "b.ivy", "c.ivy"))
        for f in (a, b, c):
            f.write_text("#lang ivy1.7\n")
        cache = FileCache()
        for f, name in ((a, "a"), (b, "b"), (c, "c")):
            cache.put(str(f), result=name, symbols=[])
        graph = IncludeGraph()
        graph.add_edge(str(b), str(a))  # b includes a
        graph.add_edge(str(c), str(a))  # c includes a
        cache.invalidate_dependents(str(a), graph)
        assert cache.get(str(a)) is not None  # a itself NOT invalidated
        assert cache.get(str(b)) is None  # b invalidated
        assert cache.get(str(c)) is None  # c invalidated


class TestFileCacheLRU:
    def test_lru_eviction_at_max_size(self, tmp_path):
        from ivy_lsp.core.indexer.file_cache import FileCache

        cache = FileCache(max_size=3)
        files = []
        for i in range(4):
            f = tmp_path / f"{i}.ivy"
            f.write_text(f"v{i}")
            files.append(f)
            cache.put(str(f), result=f"r{i}", symbols=[])
        assert cache.get(str(files[0])) is None  # evicted (LRU)
        assert cache.get(str(files[1])) is not None
        assert cache.get(str(files[3])) is not None

    def test_get_refreshes_lru_order(self, tmp_path):
        from ivy_lsp.core.indexer.file_cache import FileCache

        cache = FileCache(max_size=3)
        files = []
        for i in range(3):
            f = tmp_path / f"{i}.ivy"
            f.write_text(f"v{i}")
            files.append(f)
            cache.put(str(f), result=f"r{i}", symbols=[])
        cache.get(str(files[0]))  # refresh file 0
        f3 = tmp_path / "3.ivy"
        f3.write_text("v3")
        cache.put(str(f3), result="r3", symbols=[])
        assert cache.get(str(files[0])) is not None  # refreshed, not evicted
        assert cache.get(str(files[1])) is None  # evicted


class TestFileCacheIncludes:
    def test_cached_file_stores_includes(self, tmp_path):
        from ivy_lsp.core.indexer.file_cache import FileCache

        f = tmp_path / "a.ivy"
        f.write_text("#lang ivy1.7\n")
        cache = FileCache()
        cache.put(
            str(f),
            result="ast",
            symbols=[],
            includes=["quic_types", "collections"],
        )
        entry = cache.get(str(f))
        assert entry is not None
        assert entry.includes == ["quic_types", "collections"]


class TestFileCacheStatUnderLock:
    """put() reads the file's time while it holds the cache's lock."""

    def test_an_invalidation_during_the_stat_removes_the_new_entry(
        self, tmp_path, monkeypatch
    ):
        """A call to invalidate() that comes during put()'s stat waits, then removes.

        A stat outside the lock would let it run first and find nothing to remove; the
        entry stored after it would then outlive the edit it was called for.
        """
        import os
        import threading

        from ivy_lsp.core.indexer.file_cache import FileCache

        f = tmp_path / "test.ivy"
        f.write_text("#lang ivy1.7")
        cache = FileCache(max_size=10)
        invalidating = threading.Thread(
            target=cache.invalidate, args=(str(f),), daemon=True
        )
        waited = []
        getmtime = os.path.getmtime

        def getmtime_during_an_invalidation(path):
            if not waited:
                invalidating.start()
                invalidating.join(timeout=0.2)
                waited.append(invalidating.is_alive())
            return getmtime(path)

        with monkeypatch.context() as patched:
            patched.setattr(os.path, "getmtime", getmtime_during_an_invalidation)
            cache.put(str(f), None, [])
            invalidating.join(timeout=5)

        assert waited == [True]
        assert cache.get(str(f)) is None


class TestCachedFileExtended:
    """CachedFile should store requirements, writes, and export_import_info."""

    def test_cache_stores_requirements(self):
        """CachedFile should store requirements alongside symbols."""
        from ivy_lsp.core.analysis.requirement_graph import RequirementNode
        from ivy_lsp.core.indexer.file_cache import CachedFile

        req = RequirementNode(
            id="test:5",
            kind="require",
            formula_text="x>0",
            line=5,
            start_col=0,
            file="test.ivy",
            monitor_action="act",
            mixin_kind="before",
        )
        entry = CachedFile(
            filepath="test.ivy",
            mtime=1234.0,
            parse_result=None,
            symbols=[],
            includes=[],
            requirements=[req],
            writes=[("act", "x", 5)],
            export_import_info={"exports": [], "imports": []},
        )
        assert len(entry.requirements) == 1
        assert entry.requirements[0].kind == "require"
        assert len(entry.writes) == 1
        assert entry.export_import_info is not None

    def test_cache_defaults_empty(self):
        """New fields default to empty when not provided."""
        from ivy_lsp.core.indexer.file_cache import CachedFile

        entry = CachedFile(
            filepath="test.ivy",
            mtime=1234.0,
            parse_result=None,
            symbols=[],
        )
        assert entry.requirements == []
        assert entry.writes == []
        assert entry.export_import_info is None

    def test_put_stores_requirements(self, tmp_path):
        """FileCache.put should accept and store requirement data."""
        from ivy_lsp.core.indexer.file_cache import FileCache

        f = tmp_path / "a.ivy"
        f.write_text("#lang ivy1.7\ntype t\n")
        cache = FileCache()
        reqs = [{"kind": "require", "formula": "x>0"}]
        writes = [("act", "x", 5)]
        info = {"exports": ["foo"], "imports": ["bar"]}
        cache.put(
            str(f),
            result=None,
            symbols=[],
            requirements=reqs,
            writes=writes,
            export_import_info=info,
        )
        entry = cache.get(str(f))
        assert entry is not None
        assert entry.requirements == reqs
        assert entry.writes == writes
        assert entry.export_import_info == info

    def test_put_defaults_requirements_empty(self, tmp_path):
        """FileCache.put without new params still works, defaults empty."""
        from ivy_lsp.core.indexer.file_cache import FileCache

        f = tmp_path / "a.ivy"
        f.write_text("#lang ivy1.7\n")
        cache = FileCache()
        cache.put(str(f), result=None, symbols=[])
        entry = cache.get(str(f))
        assert entry is not None
        assert entry.requirements == []
        assert entry.writes == []
        assert entry.export_import_info is None
