"""Compiles in a real child process, and the records a compiler manager logs."""

from __future__ import annotations

import multiprocessing
from contextlib import contextmanager
from unittest.mock import patch

import pytest

from ivy_lsp.core.compilation import compiler_manager as cm
from ivy_lsp.core.compilation.compiler_manager import CompilerManager
from ivy_lsp.core.compilation.ir import CompiledModuleIR

_WORKER_TIMEOUT_S = 60
REAL_COMPILE_TIMEOUT_S = 60.0


def run_worker(
    source: str, filename: str, cwd: str, scratch_dir: str
) -> CompiledModuleIR:
    """Run ``compiler_worker`` in a spawn subprocess and return its IR.

    Fails the test outright on a timeout rather than skipping. A vacuous
    skip on unchanged code would make the workspace-untouched assertions
    pass for the wrong reason (no compile ever ran), which is exactly the
    false-green risk this test suite exists to rule out.

    Args:
        source: The text to compile.
        filename: The file it is compiled as.
        cwd: The worker's directory.
        scratch_dir: Where the worker writes its scratch file.

    Returns:
        The worker's IR.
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


def assert_compile_succeeded(ir: CompiledModuleIR) -> None:
    """False-green guard: fail unless the compile actually succeeded.

    Two distinct false-green risks, both ruled out here:

    1. The old code wrote its source *after* ``import ivy.ivy_compiler``, so
       if that import ever failed, the write never happened and a test's
       workspace-untouched assertions would pass
       vacuously -- hiding the very regression they exist to catch.
       Import-error text in ``ir.errors`` would be the signature of that.
    2. Even with Ivy importable, some other mid-pipeline failure could
       still produce a (failed) IR before ever reaching the write step,
       which would make the workspace-untouched assertions pass for the
       wrong reason too. Checking ``ir.success`` rules that out.

    Args:
        ir: The compile's result.
    """
    haystack = "\n".join(ir.errors)
    for needle in ("ImportError", "ModuleNotFoundError", "No module named"):
        assert (
            needle not in haystack
        ), f"IR errors suggest Ivy was unimportable (false-green risk): {ir.errors!r}"
    assert ir.success, f"compile did not succeed: errors={ir.errors!r}"


def manager_over(resolver, timeout=REAL_COMPILE_TIMEOUT_S):
    """Return a ``CompilerManager`` over *resolver*'s flat root and layers.

    Args:
        resolver: The include resolver, staged.
        timeout: A compile's budget, in seconds.

    Returns:
        The manager. The caller shuts it down.
    """
    return CompilerManager(
        staging_dir=resolver.staging_dir, resolver=resolver, timeout=timeout
    )


@contextmanager
def spied_records():
    """Collect every ``log_phase`` call ``compiler_manager`` makes.

    Yields:
        The calls' keyword arguments, filled as they are made.
    """
    records = []
    real = cm.log_phase

    def spy(logger, **kwargs):
        records.append(kwargs)
        return real(logger, **kwargs)

    with patch.object(cm, "log_phase", side_effect=spy):
        yield records


def only_record(records, message):
    """Return the one record whose message is or starts with *message*."""
    (rec,) = [r for r in records if r["message"].startswith(message)]
    return rec
