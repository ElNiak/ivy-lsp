"""Tests for parallel deep indexing worker functions."""

import sys
import threading
from pathlib import Path

import ivy  # noqa: F401
import pytest

from ivy_lsp.core.indexer.parallel_indexer import (
    WorkerResult,
    _worker_init,
    worker_parse_file,
)
from tests.helpers.process_pools import pool_with_a_slow_worker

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

    def test_a_file_that_is_not_utf_8_fails_by_itself(self, tmp_path):
        f = tmp_path / "a.ivy"
        f.write_bytes("#lang ivy1.7\n# caf\xe9\ntype t\n".encode("latin-1"))
        result = worker_parse_file(str(f))
        assert (result.success, result.symbols) == (False, [])
        [error] = result.errors
        assert "0xe9" in error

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


class TestASlowWorker:
    """A file whose worker takes longer than ``SLOW_RESULT_SECONDS``."""

    @pytest.fixture
    def slow(self, tmp_path, monkeypatch):
        """Return the pool, four files, and a function that acts on each WARNING."""
        from ivy_lsp.core.indexer import parallel_indexer

        pool = pool_with_a_slow_worker()
        monkeypatch.setattr(parallel_indexer, "ProcessPoolExecutor", pool)
        monkeypatch.setattr(
            parallel_indexer.ParallelDeepIndexer, "SLOW_RESULT_SECONDS", 0.05
        )
        files = [str(tmp_path / f"f{i}.ivy") for i in range(4)]
        for i, path in enumerate(files):
            Path(path).write_text(f"#lang ivy1.7\ntype t{i}\n")

        def at_each_warning(act):
            warn = parallel_indexer.logger.warning

            def _warn_then_act(*args, **kwargs):
                warn(*args, **kwargs)
                act()

            monkeypatch.setattr(parallel_indexer.logger, "warning", _warn_then_act)

        return pool, files, at_each_warning

    def test_its_late_result_is_used_and_a_warning_names_the_file(self, slow, caplog):
        from ivy_lsp.core.indexer.parallel_indexer import ParallelDeepIndexer

        pool, files, at_each_warning = slow
        # Released some waits later: one WARNING, not one for each wait.
        at_each_warning(lambda: threading.Timer(0.3, pool.released.set).start())

        results = ParallelDeepIndexer(num_workers=2).parse_files(files)

        assert [path for path in files if results[path].success] == files
        named = [r for r in caplog.records if files[0] in r.getMessage()]
        assert [r.levelname for r in named] == ["WARNING"]

    def test_a_stop_ends_the_wait_and_drops_the_other_files(self, slow):
        from ivy_lsp.core.indexer.parallel_indexer import ParallelDeepIndexer

        pool, files, at_each_warning = slow
        stop = threading.Event()
        at_each_warning(stop.set)

        results = ParallelDeepIndexer(num_workers=2, stop_event=stop).parse_files(files)

        assert results == {}
        assert pool.read == files[:1]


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
