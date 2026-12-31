"""Tests for the compiler adapter and snapshots.

The adapter compiles through a real ``CompilerManager``; only the spawned child
is faked, with the compile-queue tests' harness.
"""

import dataclasses
import threading
from unittest.mock import patch

import pytest

from ivy_lsp.core.adapters.compiler_adapter import CompilerAdapter
from ivy_lsp.core.adapters.protocols import CompileResult
from ivy_lsp.core.compilation.ir import CompiledModuleIR
from ivy_lsp.core.semantic.snapshots import (
    ModuleSnapshot,
    SignatureSnapshot,
    SortInfo,
    SymbolInfo,
)
from tests.helpers.compile_queue import WAIT, compile_queue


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
        with compile_queue(timeout=5.0) as (mgr, h):
            h.plan("/w/t.ivy", finish_after=0.0)
            result = CompilerAdapter(mgr).compile("#lang ivy1.7\ntype t\n", "/w/t.ivy")

        assert isinstance(result, CompileResult)
        assert result.success is True
        assert result.module_snapshot is not None
        assert result.signature_snapshot is result.module_snapshot.signature

    def test_a_compile_error_returns_the_childs_errors(self):
        failed = CompiledModuleIR.empty("/w/t.ivy", errors=["t.ivy(2): error: boom"])
        with compile_queue(timeout=5.0) as (mgr, h):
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

    with compile_queue(timeout=5.0) as (mgr, h):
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


class _Delivers:
    """A manager whose every compile, waited for or not, gives back *ir*."""

    def __init__(self, ir: CompiledModuleIR) -> None:
        self.ir = ir

    def compile_sync(self, source, filepath, cancelled=None):
        return self.ir

    def compile_async(self, source, filepath, callback):
        callback(self.ir)


def _compile_through(path: str, ir: CompiledModuleIR) -> CompileResult:
    adapter = CompilerAdapter(_Delivers(ir))
    if path == "sync":
        return adapter.compile("#lang ivy1.7\n", "/w/t.ivy")
    results = []
    adapter.compile_background("#lang ivy1.7\n", "/w/t.ivy", callback=results.append)
    (result,) = results
    return result


_OUTCOMES = ["success", "compile-error", "snapshot-failure"]


def _record_of(outcome: str, **fields) -> CompiledModuleIR:
    """The record a compile with *outcome* delivers, carrying *fields*."""
    if outcome == "compile-error":
        ir = CompiledModuleIR.empty("/w/t.ivy", errors=["boom"], cause="compile_error")
    else:
        ir = CompiledModuleIR(success=True, source_file="/w/t.ivy")
    return dataclasses.replace(ir, **fields)


def _result_of(outcome: str, path: str, ir: CompiledModuleIR) -> CompileResult:
    """The adapter's result for *ir*; a snapshot failure fails the conversion."""
    if outcome == "snapshot-failure":
        with patch.object(
            ModuleSnapshot, "from_ir", side_effect=ValueError("no snapshot")
        ):
            return _compile_through(path, ir)
    return _compile_through(path, ir)


class TestTheResultSaysWhetherTheClosureChanged:
    """Every result the adapter makes carries its record's ``closure_changed``."""

    def test_a_result_made_by_hand_has_an_unchanged_closure(self):
        assert CompileResult().closure_changed is False

    @pytest.mark.parametrize("changed", [True, False])
    @pytest.mark.parametrize("path", ["sync", "background"])
    @pytest.mark.parametrize("outcome", _OUTCOMES)
    def test_each_result_carries_it_from_the_record(self, outcome, path, changed):
        ir = _record_of(outcome, closure_changed=changed)
        result = _result_of(outcome, path, ir)

        assert result.success is (outcome == "success")
        assert result.ir is ir
        assert result.closure_changed is changed


class TestTheResultCarriesItsSubmissionOrder:
    """Every result the adapter makes carries its record's ``submission_order``."""

    def test_a_result_made_by_hand_has_no_order(self):
        assert CompileResult().submission_order is None

    @pytest.mark.parametrize("path", ["sync", "background"])
    @pytest.mark.parametrize("outcome", _OUTCOMES)
    def test_each_result_carries_it_from_the_record(self, outcome, path):
        ir = _record_of(outcome, submission_order=7)
        result = _result_of(outcome, path, ir)

        assert result.success is (outcome == "success")
        assert result.ir is ir
        assert result.submission_order == 7
