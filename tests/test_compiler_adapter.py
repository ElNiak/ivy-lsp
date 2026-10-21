"""Tests for the compiler adapter and snapshots.

The adapter compiles through a real ``CompilerManager``; only the spawned child
is faked, with the compile-queue tests' harness.
"""

import threading

from test_compile_queue_manager import WAIT, _queue

from ivy_lsp.core.adapters.compiler_adapter import CompilerAdapter
from ivy_lsp.core.adapters.protocols import CompileResult
from ivy_lsp.core.compilation.ir import CompiledModuleIR
from ivy_lsp.core.semantic.snapshots import (
    ModuleSnapshot,
    SignatureSnapshot,
    SortInfo,
    SymbolInfo,
)


class TestSnapshots:
    def test_sort_info_defaults(self):
        s = SortInfo(name="bool")
        assert s.arity == 0
        assert s.params == []
        assert s.is_uninterpreted is False

    def test_symbol_info_defaults(self):
        s = SymbolInfo(name="foo")
        assert s.sort is None
        assert s.is_action is False

    def test_signature_snapshot_defaults(self):
        ss = SignatureSnapshot()
        assert ss.sorts == {}
        assert ss.symbols == {}

    def test_module_snapshot_defaults(self):
        ms = ModuleSnapshot()
        assert ms.signature is None
        assert ms.axioms == []


class TestCompilerAdapter:
    """The adapter over a real manager, its child faked."""

    def test_a_successful_compile_returns_both_snapshots(self):
        with _queue(timeout=5.0) as (mgr, h):
            h.plan("/w/t.ivy", finish_after=0.0)
            result = CompilerAdapter(mgr).compile("#lang ivy1.7\ntype t\n", "/w/t.ivy")

        assert isinstance(result, CompileResult)
        assert result.success is True
        assert result.module_snapshot is not None
        assert result.signature_snapshot is result.module_snapshot.signature

    def test_a_compile_error_returns_the_childs_errors(self):
        failed = CompiledModuleIR.empty("/w/t.ivy", errors=["t.ivy(2): error: boom"])
        with _queue(timeout=5.0) as (mgr, h):
            h.plan("/w/t.ivy", finish_after=0.0, payload=failed)
            result = CompilerAdapter(mgr).compile("#lang ivy1.7\ntype t\n", "/w/t.ivy")

        assert result.success is False
        assert result.module_snapshot is None
        assert [(e.message, e.file) for e in result.errors] == [
            ("t.ivy(2): error: boom", "/w/t.ivy")
        ]


def _background(payload=None):
    """Run one ``compile_background``; return every result its callback got."""
    results = []
    called = threading.Event()

    def capture(result):
        results.append(result)
        called.set()

    with _queue(timeout=5.0) as (mgr, h):
        h.plan("/w/t.ivy", finish_after=0.0, payload=payload)
        CompilerAdapter(mgr).compile_background(
            "#lang ivy1.7\n", "/w/t.ivy", callback=capture
        )
        assert called.wait(WAIT), "the callback never fired"
    return results


class TestBackgroundCallbackGuarantee:
    """The callback fires exactly once, whatever the compile's end."""

    def test_callback_fires_once_on_a_crashed_compile(self):
        (result,) = _background(payload=EOFError())

        assert result.success is False
        assert [e.message for e in result.errors] == [
            "Compilation subprocess crashed without producing output"
        ]

    def test_callback_fires_once_on_success(self):
        (result,) = _background()

        assert result.success is True
        assert result.module_snapshot is not None
