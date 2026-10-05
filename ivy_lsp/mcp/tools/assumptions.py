"""Assumption-audit MCP tool: ivy_assumptions."""

from __future__ import annotations

import logging
import os
from typing import Any, Literal

from ivy_lsp.core.analysis.assumptions import audit_assumptions, collect_assumptions
from ivy_lsp.infra.observability import trace_tool
from ivy_lsp.mcp.tools import error_response, safe_tool
from ivy_lsp.mcp.tools._helpers import validated_path_or_error

logger = logging.getLogger(__name__)


def _compile_snapshot(abs_path: str, ctx: Any):
    """Compile one file and return its ModuleSnapshot, or an error dict."""
    try:
        from ivy_lsp.core.adapters.compiler_adapter import CompilerAdapter
    except ImportError as exc:
        return None, error_response(f"Compiler adapter unavailable: {exc}")

    try:
        with open(abs_path, encoding="utf-8", errors="replace") as f:
            source = f.read()
    except OSError as exc:
        return None, error_response(f"Could not read {abs_path}: {exc}")

    adapter = CompilerAdapter(
        staging_dir=getattr(ctx, "staging_dir", None), holder="ivy_assumptions"
    )
    result = adapter.compile(source, os.path.basename(abs_path))
    snapshot = getattr(result, "module_snapshot", None)
    if snapshot is None:
        errors = [
            getattr(e, "message", str(e)) for e in (getattr(result, "errors", []) or [])
        ]
        return None, error_response(
            "Could not build a module snapshot; the file must compile before its "
            "assumptions can be audited. "
            + ("First error: " + errors[0] if errors else "No compiler error reported.")
        )
    return snapshot, None


def register_assumption_tools(mcp: Any, ctx: Any) -> None:
    """Register the assumption-audit MCP tool."""

    @mcp.tool()
    @safe_tool(ctx=ctx)
    async def ivy_assumptions(
        relative_path: str,
        mode: Literal["list", "audit"] = "audit",
    ) -> dict:
        """Reports what a spec's axioms assume, and whether a PASS can be trusted.

        A passing `ivy_verify` does not mean the spec is sound at runtime.
        Verification reasons over a finite abstraction, but the generated tester
        registers an uninterpreted Ivy sort with `mk_int`, making it an infinite
        Z3 `Int`. A totality axiom over such a sort forces the solver to decide a
        relation over infinitely many pairs and it never converges -- while
        `ivy_compile`, `ivy_check` and the requirement manifest all report
        healthy. This tool is the check none of those perform.

        Modes:
        - list: introspection only -- every axiom, its detected shape, and the
          sorts it constrains. Renders no verdict.
        - audit: the same data plus `trusted` (False when any axiom would make
          the generated tester unsolvable), `errors`, and a one-line `summary`.

        Use audit before trusting a PASS; use list when exploring a model.

        Args:
            relative_path: Workspace-relative path to the .ivy file.
            mode: "audit" (default) for a verdict, "list" for introspection only.

        Returns:
            {axioms, axiom_count, uninterpreted_sorts, isolates} for list; that
            plus {trusted, errors, summary} for audit.
        """
        if mode not in ("list", "audit"):
            return error_response(f"Unknown mode '{mode}'. Valid: list, audit.")

        with trace_tool(
            "ivy_assumptions", {"relative_path": relative_path, "mode": mode}
        ) as _tt:
            abs_path, err = validated_path_or_error(ctx, relative_path)
            if err:
                _tt[0] = err
                return err
            assert abs_path is not None
            if not os.path.isfile(abs_path):
                err = error_response(f"File not found: {relative_path}")
                _tt[0] = err
                return err

            snapshot, snap_err = _compile_snapshot(abs_path, ctx)
            if snap_err:
                _tt[0] = snap_err
                return snap_err

            report = (
                collect_assumptions(snapshot)
                if mode == "list"
                else audit_assumptions(snapshot)
            )
            report["file"] = relative_path
            report["mode"] = mode
            return report
