"""Assumption-audit MCP tool: ivy_assumptions."""

from __future__ import annotations

import asyncio
import os
import threading
from typing import Any, Callable, Literal, Optional, get_args

from ivy_lsp.core.adapters.compiler_adapter import CompilerAdapter
from ivy_lsp.core.adapters.protocols import CompileResult
from ivy_lsp.core.analysis.assumptions import audit_assumptions, collect_assumptions
from ivy_lsp.infra.observability import get_logger, trace_tool
from ivy_lsp.infra.progress import set_detail
from ivy_lsp.mcp import outcome as _outcome
from ivy_lsp.mcp.context import NoWorkspaceIndex
from ivy_lsp.mcp.tools import (
    error_response,
    file_not_found,
    invalid_argument,
    safe_tool,
)
from ivy_lsp.mcp.tools._helpers import _typed, validated_path_or_error

logger = get_logger(__name__)

_TOOL = "ivy_assumptions"

# One lock per file, so two calls on one file take turns: a second compile of
# a path supersedes the first in the compile manager.
_file_locks: dict[str, threading.Lock] = {}
_file_locks_guard = threading.Lock()

# How often a call waiting its turn looks whether it was cancelled, and a cancelled
# call whether its work has ended.
_TURN_POLL_S = 0.1

# What a failed compile that never reported compile errors went through.
_NOT_COMPILED = {
    "queue_timeout": "the compile queue stalled before this compile could start",
    "crashed": "the compile subprocess crashed",
    "timed_out": "the compile ran past its time budget and was stopped",
}

# The INCOMPLETE reason of each of those: the compile stopped before it
# finished, so nothing about the model is known.
_NOT_COMPILED_REASONS = {
    "queue_timeout": "queue_timeout",
    "crashed": "aborted",
    "timed_out": "timeout",
}


class _UnreadableSource(Exception):
    """The file to compile could not be read (its ``OSError`` is the cause)."""


def _compile_alone(
    manager: Any, abs_path: str, cancelled: threading.Event
) -> Optional[CompileResult]:
    """Read and compile *abs_path* while no other call compiles the same file.

    The file is read once this call has its turn, so a call that waited
    compiles the text as it is then.

    Args:
        manager: The compile manager.
        abs_path: The file's absolute path.
        cancelled: Set when the call was cancelled or its budget ran out. A call
            still waiting its turn then leaves without compiling, and one whose
            compile runs ends that compile.

    Returns:
        The compile's result, or None when the call was cancelled first. A
        cancelled call reads neither.

    Raises:
        _UnreadableSource: If the file cannot be read. An ``OSError`` from the
            compile itself propagates unchanged.
    """
    with _file_locks_guard:
        lock = _file_locks.setdefault(abs_path, threading.Lock())
    while not lock.acquire(timeout=_TURN_POLL_S):
        if cancelled.is_set():
            return None
    try:
        if cancelled.is_set():
            return None
        try:
            with open(abs_path, encoding="utf-8", errors="replace") as f:
                source = f.read()
        except OSError as exc:
            raise _UnreadableSource(str(exc)) from exc
        return CompilerAdapter(manager).compile(
            source, abs_path, cancelled=cancelled.is_set
        )
    finally:
        lock.release()


def _no_snapshot_message(result: CompileResult) -> str:
    """Say why *result* holds no snapshot: a compile error, or what happened."""
    errors = [e.message for e in result.errors]
    if result.cause == "compile_error":
        return (
            "Could not build a module snapshot; the file must compile before its "
            "assumptions can be audited. "
            + ("First error: " + errors[0] if errors else "No compiler error reported.")
        )
    if result.marker == "superseded":
        what = "a newer compile of the same file superseded this one"
    elif result.marker is not None:
        what = f"the compile was withdrawn ({result.marker})"
    else:
        what = _NOT_COMPILED.get(
            result.cause or "", "the compile did not produce a usable result"
        )
    detail = f" Detail: {errors[0]}" if errors else ""
    return f"Could not build a module snapshot: {what}; nothing was audited.{detail}"


def _no_snapshot_reply(result: CompileResult) -> dict:
    """The reply to a compile that gave no snapshot, typed by why it gave none.

    A compile that reported errors reads FAIL ``diagnostic_error``, its errors
    the evidence; one that reported none reads INCOMPLETE ``aborted``. A
    withdrawn compile reads INCOMPLETE ``cancelled``, and one that stalled in
    the queue, timed out or crashed reads INCOMPLETE by its own reason. Any
    other cause keeps the untyped reply. The checks run in
    :func:`_no_snapshot_message`'s order.

    Args:
        result: The compile's result, which holds no module snapshot.

    Returns:
        ``{success: False, message}``, with ``outcome`` when the cause is known.
    """
    reply = error_response(_no_snapshot_message(result))
    if result.cause == "compile_error":
        if not result.errors:
            return _typed(reply, _TOOL, _outcome.INCOMPLETE, "aborted")
        return _compile_error_failure(reply, result)
    if result.marker is not None:
        return _typed(reply, _TOOL, _outcome.INCOMPLETE, "cancelled")
    reason = _NOT_COMPILED_REASONS.get(result.cause or "")
    if reason is None:
        return reply
    return _typed(reply, _TOOL, _outcome.INCOMPLETE, reason)


def _compile_error_failure(reply: dict, result: CompileResult) -> dict:
    """Type *reply* FAIL ``diagnostic_error``, the compile's errors its evidence.

    Each error is one obligation the compile evaluated and refuted, as for a
    model ``ivy_verify`` could not load; the subjects are the files the errors
    name.

    Args:
        reply: The untyped ``{success: False, message}`` reply.
        result: The compile's result, with at least one error.

    Returns:
        *reply*, carrying the outcome.
    """
    subjects: list[str] = []
    for error in result.errors:
        if error.file and error.file not in subjects:
            subjects.append(error.file)
    out = _outcome.make(
        _TOOL,
        _outcome.FAIL,
        reason="diagnostic_error",
        detail=reply["message"],
        evidence_=_outcome.evidence(
            "diagnostics",
            evaluated=len(result.errors),
            refuted=len(result.errors),
            subjects=subjects,
        ),
    )
    out["partial"] = _outcome.is_partial(out["reason"])
    _outcome.validate(out)
    reply["outcome"] = out
    return reply


def _report_outcome(report: dict, relative_path: str, mode: str) -> dict:
    """The outcome of a list or an audit, its evidence the one file read.

    An audit reads FAIL ``diagnostic_error`` when an axiom makes the generated
    tester unsolvable, and PASS otherwise, its detail the report's summary. A
    list renders no trust verdict and reads PASS.

    Args:
        report: The list or audit report.
        relative_path: The file, as the call named it.
        mode: ``"list"`` or ``"audit"``.

    Returns:
        A validated outcome envelope.
    """
    untrusted = mode == "audit" and report["trusted"] is False
    ev = _outcome.evidence(
        "files",
        evaluated=1,
        discharged=0 if untrusted else 1,
        refuted=1 if untrusted else 0,
        subjects=[relative_path],
    )
    if untrusted:
        errors = report["errors"]
        out = _outcome.make(
            _TOOL,
            _outcome.FAIL,
            reason="diagnostic_error",
            detail=(
                f"{len(errors)} of {report['axiom_count']} axiom(s) make the "
                "generated tester unsolvable: "
                + "; ".join(error["formula"] for error in errors)
            ),
            evidence_=ev,
        )
    else:
        detail = report["summary"] if mode == "audit" else ""
        out = _outcome.make(_TOOL, _outcome.PASS, detail=detail, evidence_=ev)
    out["partial"] = _outcome.is_partial(out["reason"])
    _outcome.validate(out)
    return out


def _compile_manager(ctx: Any):
    """Return the compile manager a call on *ctx* compiles through.

    The MCP process's is ``ctx.compiler_manager``. A Language Server's sidecar
    has none there, and builds its own through ``ctx.sidecar_compile_manager``.

    Args:
        ctx: The tool context.

    Returns:
        ``(manager, None)``, or ``(None, error dict)``.
    """
    if ctx.compiler_manager is not None:
        return ctx.compiler_manager, None
    if ctx.sidecar_compile_manager is None:
        return None, error_response(
            "This server has no compile manager, so ivy_assumptions cannot "
            "compile; the MCP server log says why it did not start."
        )
    try:
        return ctx.sidecar_compile_manager(), None
    except NoWorkspaceIndex:
        return None, error_response(
            "This server has no workspace index yet, so ivy_assumptions cannot "
            "compile; call it again once the Language Server has started indexing."
        )
    except Exception:
        # The sidecar runs inside the Language Server, so this lands in its log.
        logger.warning(
            "The sidecar could not build its compile manager; "
            "ivy_assumptions cannot compile",
            exc_info=True,
        )
        return None, error_response(
            "This server could not build its compile manager, so ivy_assumptions "
            "cannot compile; the Language Server's log says why."
        )


def _compiling_detail(manager: Any, abs_path: str) -> Callable[[], str]:
    """Return the call's detail while *abs_path* compiles, read when viewed.

    Args:
        manager: The compile manager the call compiles through.
        abs_path: The file's absolute path, the manager's key.

    Returns:
        A callable rendering ``compiling <basename>``, with
        ``, queue position N`` while the manager reports one.
    """
    name = os.path.basename(abs_path)

    def detail() -> str:
        position = manager.queue_position(abs_path)
        if position is None:
            return f"compiling {name}"
        return f"compiling {name}, queue position {position}"

    return detail


async def _compile_snapshot(abs_path: str, ctx: Any):
    """Compile one file through a compile manager; return its ModuleSnapshot.

    The compile runs in a subprocess, on the tool executor (on a sidecar, which
    has none, its event loop's default pool), keyed by the file's full path, so
    it compiles in the file's own layer directory. Calls on one file take
    turns; calls on different files run at once. A cancelled call raises once its
    compile, and every process that one started, has ended. A second cancel ends
    that wait, not the ending of the compile.

    Args:
        abs_path: The file's absolute path.
        ctx: The tool context; the manager ``_compile_manager`` finds on it
            runs the compile.

    Returns:
        ``(snapshot, None)``, or ``(None, error dict)``. The error dict for a
        compile that gave no snapshot carries its outcome when the cause is
        known (:func:`_no_snapshot_reply`).
    """
    manager, err = _compile_manager(ctx)
    if err:
        return None, err

    loop = asyncio.get_running_loop()
    cancelled = threading.Event()
    # The compile is this call's detail, never a job.
    # Set here, on the call's own task: a sidecar's default pool does not
    # carry the call's id.
    set_detail(_compiling_detail(manager, abs_path))
    # Held while the call's work runs on the executor's thread.
    working = threading.Lock()

    def work() -> Optional[CompileResult]:
        with working:
            return _compile_alone(manager, abs_path, cancelled)

    try:
        result = await loop.run_in_executor(ctx.tool_executor, work)
    except asyncio.CancelledError:
        # The cancel ends this await, not the thread. Tell the thread to stop its
        # work, and wait until it has.
        cancelled.set()
        while working.locked():
            await asyncio.sleep(_TURN_POLL_S)
        raise
    except _UnreadableSource as exc:
        return None, error_response(f"Could not read {abs_path}: {exc}")
    finally:
        set_detail(None)
    # None comes back only to a cancelled call, whose await raised above.
    assert result is not None
    if result.module_snapshot is None:
        return None, _no_snapshot_reply(result)
    return result.module_snapshot, None


_AssumptionsMode = Literal["list", "audit"]


def register_assumption_tools(mcp: Any, ctx: Any) -> None:
    """Register the assumption-audit MCP tool."""

    @mcp.tool()
    @safe_tool(ctx=ctx)
    async def ivy_assumptions(
        relative_path: str,
        mode: _AssumptionsMode = "audit",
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
          sorts it constrains. Renders no trust verdict.
        - audit: the same data plus `trusted` (False when any axiom would make
          the generated tester unsolvable), `errors`, and a one-line `summary`.

        Use audit before trusting a PASS; use list when exploring a model.

        Outcome, its evidence the file (kind `files`): list reads PASS; audit
        reads PASS when `trusted`, else FAIL `diagnostic_error`, its detail
        naming the axioms at fault. When the file gives no module snapshot:
        FAIL `diagnostic_error` on the compiler's errors (kind `diagnostics`);
        INCOMPLETE `queue_timeout`, `timeout` or `aborted` when the compile
        stalled in its queue, timed out, crashed or reported no error;
        INCOMPLETE `cancelled` when it was superseded or withdrawn; ERROR
        otherwise.

        Args:
            relative_path: Workspace-relative path to the .ivy file.
            mode: "audit" (default) for a verdict, "list" for introspection only.

        Returns:
            {axioms, axiom_count, uninterpreted_sorts, isolates, outcome} for
            list; that plus {trusted, errors, summary} for audit.
        """
        if mode not in get_args(_AssumptionsMode):
            return invalid_argument(
                _TOOL,
                f"Unknown mode '{mode}'. "
                f"Valid: {', '.join(get_args(_AssumptionsMode))}.",
            )

        with trace_tool(
            "ivy_assumptions", {"relative_path": relative_path, "mode": mode}
        ) as _tt:
            abs_path, err = validated_path_or_error(ctx, relative_path, _TOOL)
            if err:
                _tt[0] = err
                return err
            assert abs_path is not None
            if not os.path.isfile(abs_path):
                err = file_not_found(_TOOL, f"File not found: {relative_path}")
                _tt[0] = err
                return err
            if not abs_path.endswith(".ivy"):
                err = invalid_argument(
                    _TOOL,
                    "Invalid 'relative_path': it takes a model, and "
                    f"{relative_path} is not an .ivy file.",
                )
                _tt[0] = err
                return err

            snapshot, snap_err = await _compile_snapshot(abs_path, ctx)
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
            report["outcome"] = _report_outcome(report, relative_path, mode)
            return report
