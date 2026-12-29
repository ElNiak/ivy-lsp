"""Tests for the subprocess compilation worker."""

import multiprocessing
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from ivy_lsp.core.compilation.ir import CompiledModuleIR
from ivy_lsp.core.compilation.worker import compiler_worker


def _worker_without_ivy(*args) -> None:
    """Run the worker in a process where ``import ivy`` fails."""
    sys.modules["ivy"] = None
    compiler_worker(*args)


def _compiled(
    source: str,
    filename: str,
    scratch_dir: Path,
    worker: Callable[..., None] = compiler_worker,
) -> CompiledModuleIR:
    """Return what *worker* sends back from a process of its own."""
    parent_conn, child_conn = multiprocessing.Pipe(duplex=False)
    ctx = multiprocessing.get_context("spawn")
    proc = ctx.Process(
        target=worker,
        args=(source, filename, child_conn, None, str(scratch_dir)),
        daemon=True,
    )
    proc.start()
    child_conn.close()

    if not parent_conn.poll(30):
        proc.kill()
        proc.join(timeout=5)
        pytest.fail("the compile worker sent no result within 30 s")
    ir = parent_conn.recv()
    parent_conn.close()
    proc.join(timeout=5)
    assert isinstance(ir, CompiledModuleIR)
    assert ir.source_file == filename
    return ir


#: A source that compiles where Ivy can be imported.
_COMPILES = "#lang ivy1.7\n\ntype t\n\naction go(x:t)\n\nexport go\n"


class TestCompilerWorker:
    def test_worker_returns_failed_ir_when_ivy_unavailable(self, tmp_path):
        """Worker should send a failed IR when ivy is not importable.

        It must not crash the subprocess.
        """
        ir = _compiled(_COMPILES, "test.ivy", tmp_path, _worker_without_ivy)
        assert not ir.success
        assert ir.errors[0].startswith(
            ("No module named 'ivy'", "No module named 'ivy.")
        )

    def test_worker_handles_empty_source(self, tmp_path):
        """Worker should refuse an empty source without crashing."""
        ir = _compiled("", "empty.ivy", tmp_path)
        assert not ir.success
        assert 'file must begin with "#lang ivyN.N"' in ir.errors[0]

    def test_worker_compiles_a_source(self, tmp_path):
        """Worker should send what the source declares."""
        ir = _compiled(_COMPILES, "test.ivy", tmp_path)
        assert ir.success, ir.errors
        assert ir.exports == ("go",)
        assert "t" in ir.sorts
