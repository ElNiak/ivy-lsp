"""Tests for parallel deep indexing worker functions."""

import sys

import pytest

from ivy_lsp.core.indexer.parallel_indexer import (
    WorkerResult,
    _worker_init,
    worker_parse_file,
)

# Minimal .ivy source that parses via the full AST path (not fallback_scan),
# carries an `export action` so worker-side export extraction has something
# to find, and a `require` so worker-side requirement extraction has
# something to find too.
_VALID_IVY_SOURCE = (
    "#lang ivy1.7\n\ntype cid\n\n"
    "action step_0(x:cid, y:cid) = { }\n\n"
    "before step_0 {\n    require x ~= y;\n}\n\n"
    "export action step_0\n"
)


class TestWorkerResult:
    def test_dataclass_fields(self):
        r = WorkerResult(
            filepath="/tmp/a.ivy",
            success=True,
            symbols=[{"name": "t"}],
            errors=[],
            includes=["base"],
        )
        assert r.filepath == "/tmp/a.ivy"
        assert r.success is True
        assert r.symbols == [{"name": "t"}]


class TestWorkerParseFile:
    def test_fallback_on_parse_failure(self, tmp_path):
        f = tmp_path / "a.ivy"
        f.write_text("#lang ivy1.7\ntype t\n")
        # Without Ivy installed, worker falls back to fallback_scan
        result = worker_parse_file(str(f))
        assert isinstance(result, WorkerResult)
        assert result.filepath == str(f)
        assert len(result.symbols) >= 1

    def test_requirement_extraction_failure_does_not_lose_exports(
        self, tmp_path, monkeypatch
    ):
        """A requirements-extraction crash must not also null out exports.

        Mirrors scope_manager.py's two independently-guarded calls
        (_extract_file_requirements / _extract_file_exports_imports):
        each has its own try/except, so one failing never costs the
        other's result. Before the fix, parallel_indexer.py's worker
        wrapped both extract_requirements and
        extract_exports_imports_full in a single shared try/except, so a
        requirements-side exception also nulled exports that never even
        ran (and would likely have succeeded independently).
        """
        pytest.importorskip("ivy")
        f = tmp_path / "a.ivy"
        f.write_text(_VALID_IVY_SOURCE)

        def _boom(*args, **kwargs):
            raise ValueError("boom")

        monkeypatch.setattr(
            "ivy_lsp.core.analysis.requirement_extractor.extract_requirements", _boom
        )

        result = worker_parse_file(str(f))

        assert result.success is True
        assert result.requirements == []
        assert (
            result.exports is not None
        ), "exports must survive a requirements-extraction failure"
        assert any(
            "requirement" in e.lower() for e in result.errors
        ), f"expected a requirement-extraction error message, got {result.errors!r}"

    def test_export_extraction_failure_does_not_lose_requirements(
        self, tmp_path, monkeypatch
    ):
        """Mirror case: an exports-extraction crash must not lose requirements."""
        pytest.importorskip("ivy")
        f = tmp_path / "a.ivy"
        f.write_text(_VALID_IVY_SOURCE)

        def _boom(*args, **kwargs):
            raise ValueError("boom")

        monkeypatch.setattr(
            "ivy_lsp.core.analysis.requirement_extractor.extract_exports_imports_full",
            _boom,
        )

        result = worker_parse_file(str(f))

        assert result.success is True
        assert result.exports is None
        assert (
            result.requirements != []
        ), "requirements must survive an exports-extraction failure"
        assert any(
            "export" in e.lower() for e in result.errors
        ), f"expected an export-extraction error message, got {result.errors!r}"


class TestParallelDeepIndexer:
    def test_parse_files_returns_results(self, tmp_path):
        from ivy_lsp.core.indexer.parallel_indexer import ParallelDeepIndexer

        files = []
        for i in range(3):
            f = tmp_path / f"test{i}.ivy"
            f.write_text(f"#lang ivy1.7\ntype t{i}\n")
            files.append(str(f))

        indexer = ParallelDeepIndexer(num_workers=2)
        results = indexer.parse_files(files)
        assert len(results) == 3
        for filepath, result in results.items():
            assert result.filepath == filepath
            assert len(result.symbols) >= 1

    def test_serial_fallback_for_single_file(self, tmp_path):
        from ivy_lsp.core.indexer.parallel_indexer import ParallelDeepIndexer

        f = tmp_path / "single.ivy"
        f.write_text("#lang ivy1.7\ntype t\n")
        indexer = ParallelDeepIndexer(num_workers=2)
        results = indexer.parse_files([str(f)])
        assert len(results) == 1


class TestWorkerInit:
    def test_adds_new_paths(self):
        original = list(sys.path)
        try:
            _worker_init(["/fake/test/path/for/ivy"])
            assert "/fake/test/path/for/ivy" in sys.path
        finally:
            sys.path[:] = original

    def test_no_duplicates(self):
        existing = sys.path[0]
        original_len = len(sys.path)
        _worker_init([existing])
        assert len(sys.path) == original_len


class _PoolCaptured(Exception):
    """Raised by the fake pool once it has recorded its arguments.

    Deliberately not an OSError: parse_files swallows OSError around the pool.
    """


class TestPoolStartMethod:
    def test_pool_starts_workers_by_spawn(self, tmp_path, monkeypatch):
        """The deep-index pool asks for spawn, whatever the platform default.

        Fork copies a threaded server, so a worker can inherit a held lock and
        hang; on Linux the server then never exited (tacas-artifact 21).
        """
        from ivy_lsp.core.indexer import parallel_indexer
        from ivy_lsp.core.indexer.parallel_indexer import ParallelDeepIndexer

        captured = {}

        def fake_pool(*args, **kwargs):
            captured.update(kwargs)
            raise _PoolCaptured

        monkeypatch.setattr(parallel_indexer, "ProcessPoolExecutor", fake_pool)

        files = []
        for i in range(ParallelDeepIndexer.SERIAL_THRESHOLD + 1):
            f = tmp_path / f"test{i}.ivy"
            f.write_text(f"#lang ivy1.7\ntype t{i}\n")
            files.append(str(f))

        with pytest.raises(_PoolCaptured):
            ParallelDeepIndexer(num_workers=2).parse_files(files)

        assert "mp_context" in captured, "the pool takes the platform default"
        assert captured["mp_context"].get_start_method() == "spawn"
