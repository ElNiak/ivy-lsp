"""Compiler adapter for Tier 3 full-compiler analysis.

Compiles through a :class:`~ivy_lsp.core.compilation.compiler_manager.CompilerManager`,
which runs each compile in a subprocess, and turns the compiled module's IR into
module and signature snapshots. No compile runs in this process, so none holds
the parser lock.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

from ivy_lsp.core.adapters.protocols import CompileError, CompileResult
from ivy_lsp.core.semantic.snapshots import ModuleSnapshot
from ivy_lsp.infra.observability import get_logger

logger = get_logger(__name__)


class CompilerAdapter:
    """Wraps a subprocess compiler manager in the compiler-adapter interface.

    Implements :class:`~ivy_lsp.core.adapters.protocols.ICompilerAdapter`.
    """

    def __init__(self, compiler_manager: Any) -> None:
        """Initialize with the compiler manager every compile goes through.

        Args:
            compiler_manager: The subprocess compiler manager.
        """
        self._manager = compiler_manager

    def compile(
        self,
        source: str,
        filename: str,
        cancelled: Optional[Callable[[], bool]] = None,
    ) -> CompileResult:
        """Compile *source* through the compiler manager and wait for it.

        Args:
            source: The file's text.
            filename: The file's full path: it keys the manager's staging
                lookup, cache and supersession.
            cancelled: Asked while this waits; once it answers true, the compile
                is stopped and the result carries the ``cancelled`` marker.

        Returns:
            A :class:`CompileResult` with module and signature snapshots on
            success, or the compile's errors. Never raises for a failed
            compile.
        """
        ir = self._manager.compile_sync(source, filename, cancelled)
        if not ir.success:
            return CompileResult(
                success=False,
                errors=[CompileError(message=e, file=filename) for e in ir.errors],
                marker=ir.marker,
                cause=ir.cause,
                ir=ir,
                closure_changed=ir.closure_changed,
                submission_order=ir.submission_order,
            )
        try:
            module_snap = ModuleSnapshot.from_ir(ir)
            sig_snap = module_snap.signature
        except Exception:
            logger.warning("Snapshot conversion failed", exc_info=True)
            return CompileResult(
                success=False,
                errors=[
                    CompileError(
                        message="Compilation succeeded but snapshot extraction failed",
                        file=filename,
                    )
                ],
                ir=ir,
                closure_changed=ir.closure_changed,
                submission_order=ir.submission_order,
            )

        return CompileResult(
            success=True,
            module_snapshot=module_snap,
            signature_snapshot=sig_snap,
            ir=ir,
            closure_changed=ir.closure_changed,
            submission_order=ir.submission_order,
        )

    def compile_background(
        self, source: str, filename: str, callback: Optional[Callable] = None
    ) -> None:
        """Submit a compile to the compiler manager; call back with its result.

        Args:
            source: The file's text.
            filename: The file's full path.
            callback: Receives the one :class:`CompileResult`, or None.
        """

        def _on_ir(ir: Any) -> None:
            if not ir.success:
                result = CompileResult(
                    success=False,
                    errors=[CompileError(message=e, file=filename) for e in ir.errors],
                    marker=ir.marker,
                    cause=ir.cause,
                    ir=ir,
                    closure_changed=ir.closure_changed,
                    submission_order=ir.submission_order,
                )
            else:
                try:
                    module_snap = ModuleSnapshot.from_ir(ir)
                    sig_snap = module_snap.signature
                except Exception:
                    logger.warning(
                        "Snapshot conversion failed for successful compilation of %s",
                        filename,
                        exc_info=True,
                    )
                    result = CompileResult(
                        success=False,
                        errors=[
                            CompileError(
                                message=(
                                    "Compilation succeeded but snapshot "
                                    "extraction failed"
                                ),
                                file=filename,
                            )
                        ],
                        ir=ir,
                        closure_changed=ir.closure_changed,
                        submission_order=ir.submission_order,
                    )
                else:
                    result = CompileResult(
                        success=True,
                        module_snapshot=module_snap,
                        signature_snapshot=sig_snap,
                        ir=ir,
                        closure_changed=ir.closure_changed,
                        submission_order=ir.submission_order,
                    )
            if callback:
                callback(result)

        self._manager.compile_async(source, filename, _on_ir)
