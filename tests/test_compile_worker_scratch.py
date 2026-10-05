"""Tests for the compile worker's private scratch file (map #14 ticket 02).

The Tier-3 compile worker (``ivy_lsp/core/compilation/worker.py``) used to
``os.chdir(staging_dir)`` and then write the compile's source straight to
``os.path.join(staging_dir, basename)`` with ``open(..., "w")``. In
production ``staging_dir/<basename>`` is a **symlink to a real protocol
``.ivy`` file**, so every compile wrote through the symlink into the real
source (bumping its mtime, or clobbering a same-named twin from another
protocol). The worker also symlinked the entire Ivy stdlib into the staging
directory on every compile.

This module asserts the fix: the compile's source goes to a private
per-compile scratch file (``scratch_path_for``); the staging directory
(now the worker's ``cwd`` argument) is never written to; the stdlib symlink
step is gone; and ``CompilerManager`` owns the scratch file's lifecycle
(one file per compile, unlinked after; the whole directory removed on
``shutdown()``).

It also carries the ticket 16 ruling 1 self-check (no silent broad
``except`` handlers) for the two files this ticket touches.
"""

from __future__ import annotations

import multiprocessing
import os
import time

import pytest
from _silent_handlers import (
    find_silent_broad_handlers,
    find_silent_broad_handlers_in_source,
)

from ivy_lsp.core.compilation.compiler_manager import CompilerManager, _Submission
from ivy_lsp.core.compilation.ir import CompiledModuleIR

pytestmark = pytest.mark.unit

_SOURCE_A = "#lang ivy1.7\n\ntype t\n"
_SOURCE_B = "#lang ivy1.7\n\ntype t2\n"
_FIXED_PAST_MTIME = 1_000_000_000  # 2001-09-09 -- clearly not "now"
_WORKER_TIMEOUT_S = 60


def _run_worker(
    source: str, filename: str, cwd: str, scratch_dir: str
) -> CompiledModuleIR:
    """Run ``compiler_worker`` in a spawn subprocess and return its IR.

    Fails the test outright on a timeout rather than skipping. A vacuous
    skip on unchanged code would make the workspace-untouched assertions
    pass for the wrong reason (no compile ever ran), which is exactly the
    false-green risk this test suite exists to rule out.
    """
    from ivy_lsp.core.compilation.worker import compiler_worker

    parent_conn, child_conn = multiprocessing.Pipe(duplex=False)
    ctx = multiprocessing.get_context("spawn")
    proc = ctx.Process(
        target=compiler_worker,
        args=(source, filename, child_conn, cwd, scratch_dir),
        daemon=True,
    )
    proc.start()
    child_conn.close()
    try:
        if not parent_conn.poll(_WORKER_TIMEOUT_S):
            proc.kill()
            proc.join(timeout=5)
            pytest.fail(
                f"compiler_worker timed out after {_WORKER_TIMEOUT_S}s compiling "
                f"{filename!r} (cwd={cwd!r}, scratch_dir={scratch_dir!r})"
            )
        ir = parent_conn.recv()
    finally:
        parent_conn.close()
        proc.join(timeout=5)
    assert isinstance(ir, CompiledModuleIR)
    return ir


def _assert_compile_succeeded(ir: CompiledModuleIR) -> None:
    """False-green guard: fail unless the compile actually succeeded.

    Two distinct false-green risks, both ruled out here:

    1. The old code wrote its source *after* ``import ivy.ivy_compiler``, so
       if that import ever failed, the write never happened and the
       workspace-untouched assertions elsewhere in this module would pass
       vacuously -- hiding the very regression this suite exists to catch.
       Import-error text in ``ir.errors`` would be the signature of that.
    2. Even with Ivy importable, some other mid-pipeline failure could
       still produce a (failed) IR before ever reaching the write step,
       which would make the workspace-untouched assertions pass for the
       wrong reason too. Checking ``ir.success`` rules that out.
    """
    haystack = "\n".join(ir.errors)
    for needle in ("ImportError", "ModuleNotFoundError", "No module named"):
        assert (
            needle not in haystack
        ), f"IR errors suggest Ivy was unimportable (false-green risk): {ir.errors!r}"
    assert ir.success, f"compile did not succeed: errors={ir.errors!r}"


def _make_workspace(tmp_path):
    """Build a real file, a staging symlink to it, and an empty scratch dir.

    tmp_path/ws/proto/foo.ivy holds content A with an aged mtime;
    tmp_path/staging/foo.ivy is a symlink to it; tmp_path/scratch/ is empty.
    """
    ws_dir = tmp_path / "ws" / "proto"
    ws_dir.mkdir(parents=True)
    real_file = ws_dir / "foo.ivy"
    real_file.write_text(_SOURCE_A)
    os.utime(str(real_file), (_FIXED_PAST_MTIME, _FIXED_PAST_MTIME))

    staging_dir = tmp_path / "staging"
    staging_dir.mkdir()
    (staging_dir / "foo.ivy").symlink_to(real_file)

    scratch_dir = tmp_path / "scratch"
    scratch_dir.mkdir()

    return real_file, staging_dir, scratch_dir


class TestCompileWorkerScratch:
    def test_real_file_untouched_by_compile(self, tmp_path):
        """A compile through a staging symlink must not touch the real file."""
        real_file, staging_dir, scratch_dir = _make_workspace(tmp_path)

        ir = _run_worker(_SOURCE_B, str(real_file), str(staging_dir), str(scratch_dir))

        _assert_compile_succeeded(ir)
        assert real_file.read_bytes() == _SOURCE_A.encode()
        assert os.stat(str(real_file)).st_mtime == _FIXED_PAST_MTIME

    def test_no_stdlib_symlinks_left_in_staging(self, tmp_path):
        """The worker must no longer symlink the Ivy stdlib into the staging dir."""
        real_file, staging_dir, scratch_dir = _make_workspace(tmp_path)

        ir = _run_worker(_SOURCE_B, str(real_file), str(staging_dir), str(scratch_dir))

        _assert_compile_succeeded(ir)
        assert sorted(os.listdir(str(staging_dir))) == ["foo.ivy"]

    def test_manager_scratch_file_cleaned_up_per_compile_and_on_shutdown(
        self, tmp_path
    ):
        """CompilerManager removes each scratch file, and the dir on shutdown()."""
        real_file, staging_dir, _scratch_dir = _make_workspace(tmp_path)

        mgr = CompilerManager(staging_dir=str(staging_dir), timeout=60)
        scratch_dir = mgr._scratch_dir
        try:
            ir = mgr.compile_sync(_SOURCE_B, str(real_file))
            _assert_compile_succeeded(ir)
            assert real_file.read_bytes() == _SOURCE_A.encode()
            # compile_sync's callback fires (and its Event is set) inside
            # the waiter thread's try block, slightly before that thread's
            # `finally` unlinks the scratch file -- poll briefly instead of
            # asserting the instant compile_sync returns, to avoid a race.
            deadline = time.monotonic() + 5.0
            while os.listdir(scratch_dir) and time.monotonic() < deadline:
                time.sleep(0.05)
            assert os.listdir(scratch_dir) == []
        finally:
            mgr.shutdown()
        assert not os.path.exists(scratch_dir)

    def test_shutdown_tolerates_unstarted_process_in_active(self):
        """shutdown() tolerates a registered, never-started Process in ``_active``.

        Such a process is e.g. still queued behind the semaphore; shutdown()
        must not raise and must still remove the scratch dir.
        ``Process.kill()``/``.join()`` on a never-started process raise
        (``AttributeError`` / ``AssertionError`` respectively, since
        ``_popen`` is unset); shutdown()'s original handler only caught
        ``(OSError, ProcessLookupError)``, so it aborted before
        ``_active.clear()``, the join loop, and the scratch-dir ``rmtree``.
        """
        mgr = CompilerManager(staging_dir=None, timeout=60)
        scratch_dir = mgr._scratch_dir
        ctx = multiprocessing.get_context("spawn")
        unstarted_proc = ctx.Process(daemon=True)  # never .start()ed
        mgr._active["queued.ivy"] = _Submission(
            filepath="queued.ivy",
            proc=unstarted_proc,
            staging="flat",
            submitted_at=time.time(),
            position=1,
        )

        mgr.shutdown()  # must not raise

        assert not os.path.exists(scratch_dir)


class TestNoSilentBroadHandlers:
    """Ticket 16 ruling 1: no silent broad ``except`` may remain in a touched file."""

    def test_helper_detects_silent_but_not_warning_or_debug_only(self):
        """Self-test: the helper flags no-log and INFO-only handlers, nothing else.

        It flags a handler with no log at all, and
        one whose only log is INFO (a plain ``.info()`` call or
        ``.log(logging.INFO, ...)``) -- INFO must behave exactly like no log
        at all. It must NOT flag WARNING+, or DEBUG-only (plain ``.debug()``
        or ``.log(logging.DEBUG, ...)``), which the ruling exempts.

        Each ``except`` line is tagged ``# SILENT`` or ``# OK`` so the
        assertions below are driven by those markers rather than by
        fragile line-text matching.
        """
        sample = """
import logging

logger = logging.getLogger(__name__)


def silent_no_log():
    try:
        risky()
    except Exception:  # SILENT: no log at all
        pass


def silent_info_only():
    try:
        risky()
    except Exception as exc:  # SILENT: INFO alone is not enough
        logger.info("boom: %s", exc)


def silent_log_info():
    try:
        risky()
    except Exception as exc:  # SILENT: logger.log(INFO, ...) is not enough
        logger.log(logging.INFO, "boom: %s", exc)


def warns():
    try:
        risky()
    except Exception as exc:  # OK: WARNING+
        logger.warning("boom: %s", exc)


def debug_only():
    try:
        risky()
    except Exception as exc:  # OK: DEBUG-only is exempted
        logger.debug("boom: %s", exc)


def log_debug_only():
    try:
        risky()
    except Exception as exc:  # OK: logger.log(DEBUG, ...) is exempted
        logger.log(logging.DEBUG, "boom: %s", exc)
"""
        lines = sample.splitlines()
        expected_silent = {i + 1 for i, line in enumerate(lines) if "# SILENT" in line}
        expected_ok = {i + 1 for i, line in enumerate(lines) if "# OK" in line}
        assert (
            len(expected_silent) == 3 and len(expected_ok) == 3
        )  # sanity on the fixture itself

        findings = find_silent_broad_handlers_in_source(sample, filename="<sample>")
        found_linenos = {lineno for lineno, _reason in findings}

        assert found_linenos == expected_silent
        assert found_linenos.isdisjoint(expected_ok)

    def test_worker_has_no_silent_broad_handlers(self):
        path = os.path.join(
            os.path.dirname(__file__),
            "..",
            "ivy_lsp",
            "core",
            "compilation",
            "worker.py",
        )
        assert find_silent_broad_handlers(path) == []

    def test_compiler_manager_has_no_silent_broad_handlers(self):
        path = os.path.join(
            os.path.dirname(__file__),
            "..",
            "ivy_lsp",
            "core",
            "compilation",
            "compiler_manager.py",
        )
        assert find_silent_broad_handlers(path) == []
