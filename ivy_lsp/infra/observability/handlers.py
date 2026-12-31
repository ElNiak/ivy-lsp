"""Repeated log messages and debug tracing for the Ivy LSP server.

Consolidates the count of repeated messages, the debug tracer, and tool tracing
into a single module.  The ``LspLogHandler`` class has been extracted to
``ivy_lsp.lsp.lsp_log_handler`` (it depends on the LSP server type).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
import traceback
from contextlib import contextmanager
from typing import Any, Dict, Generator, List, Optional, Tuple

from ivy_lsp.infra.utils.private_files import (
    PrivateRotatingFileHandler,
    make_private_folder,
)
from ivy_lsp.infra.utils.shared_folder import OwnRotatingFileHandler

logger = logging.getLogger(__name__)

# --- Repeated Messages ---


class ShownMessages:
    """The messages shown in the current period, and how often each came again.

    Two messages are the same when their file, line, level, text and exception are
    the same. Exceptions are the same when their types and texts are: not their
    tracebacks, as one error can be raised again from elsewhere.

    The first message to arrive *period* seconds or more after a period began ends
    it: every message is forgotten, so each can show again. No timer runs, so what
    was repeated is told with that message.

    It holds no lock: the caller lets one thread in at a time.
    """

    def __init__(self, period: float = 60.0) -> None:
        """Initialize with nothing shown; the first message begins a period.

        Args:
            period: How long a period lasts at least, in seconds.
        """
        self._period = period
        self._period_start = float("-inf")
        # The start of each message's text and how often it came again. The key
        # holds a hash of the words, as a text can be a whole reply to the editor.
        self._repeats: Dict[Tuple[str, int, int, int], Tuple[str, int]] = {}

    def admit(self, record: logging.LogRecord, now: float) -> Optional[str]:
        """Count *record* as shown, or as one more repeat of a shown message.

        Args:
            record: The record about to be shown.
            now: The monotonic time.

        Returns:
            None for a repeat, which is not to be shown. Otherwise the messages
            repeated in the period this record ended and how often each was, or
            an empty string when there is nothing to tell.
        """
        ended: List[Tuple[str, int]] = []
        if now - self._period_start >= self._period:
            ended = [repeat for repeat in self._repeats.values() if repeat[1]]
            self._repeats = {}
            self._period_start = now
        text, error = record.getMessage(), ""
        if record.exc_info:
            error = "".join(traceback.format_exception_only(*record.exc_info[:2]))
        key = (record.pathname, record.lineno, record.levelno, hash((text, error)))
        if key in self._repeats:
            start, count = self._repeats[key]
            self._repeats[key] = (start, count + 1)
            return None
        self._repeats[key] = (_start_of(text), 0)
        return _repeats_text(ended) if ended else ""


def _start_of(text: str) -> str:
    """Return the first 60 characters of *text*, on one line."""
    start = " ".join(text[:60].split())
    return f"{start}..." if len(text) > 60 else start


def _repeats_text(repeats: List[Tuple[str, int]]) -> str:
    """Name the three most repeated messages, and count the others.

    Args:
        repeats: The start of each repeated message, and how often it was hidden.

    Returns:
        A text such as ``hidden: "parser busy" repeated 4 times``.
    """

    def _times(count: int) -> str:
        return f"repeated {count} time{'' if count == 1 else 's'}"

    ranked = sorted(repeats, key=lambda repeat: repeat[1], reverse=True)
    parts = [f'"{start}" {_times(count)}' for start, count in ranked[:3]]
    rest = [count for _, count in ranked[3:]]
    if rest:
        parts.append(
            f"{len(rest)} other message{'' if len(rest) == 1 else 's'} "
            f"{_times(sum(rest))} in all"
        )
    return f"hidden: {', '.join(parts)}"


# --- Debug Tracer ---


class DebugTracer:
    """Human-readable debug tracer writing to a dedicated log file.

    Uses a private Python logger (``ivy_lsp.debug_trace``) with
    ``propagate=False`` so output is isolated from stderr/LSP handlers.
    """

    _MAX_OUTPUT_LEN = 2000

    def __init__(self, log_path: str, *, in_shared_folder: bool = False) -> None:
        """Initialize the tracer with a rotating log file at *log_path*.

        Args:
            log_path: The trace file.
            in_shared_folder: Others can foresee the path and write to its folder,
                so a link or another user's file there is refused.

        Raises:
            OSError: The file cannot be opened, or is refused.
        """
        self._logger = logging.getLogger("ivy_lsp.debug_trace")
        self._logger.propagate = False
        self._logger.setLevel(logging.DEBUG)

        # Remove any existing handlers (e.g. from re-init)
        for h in self._logger.handlers[:]:
            self._logger.removeHandler(h)
            h.close()

        handler_type = (
            OwnRotatingFileHandler if in_shared_folder else PrivateRotatingFileHandler
        )
        handler = handler_type(
            log_path,
            maxBytes=5 * 1024 * 1024,  # 5 MB
            backupCount=2,
            encoding="utf-8",
        )
        handler.setFormatter(logging.Formatter("%(message)s"))
        self._logger.addHandler(handler)
        self._log_path = log_path
        self._logger.debug(
            "=== IVY LSP DEBUG TRACE STARTED === [%s]",
            time.strftime("%Y-%m-%d %H:%M:%S"),
        )

    @property
    def log_path(self) -> str:
        """Return the path to the active debug log file."""
        return self._log_path

    def trace_tier_selection(
        self,
        filepath: str,
        result: Any,
    ) -> None:
        """Log parser tier selection for a file.

        Args:
            filepath: The file that was parsed.
            result: An ``ExtractionResult`` with tier_used, errors, timing_ms,
                    symbol_count, and includes.
        """
        lines: List[str] = []
        lines.append("")
        lines.append(f"=== PARSER TIER === [{time.strftime('%Y-%m-%d %H:%M:%S')}]")
        lines.append(f"File:     {os.path.basename(filepath)}")

        # Report each tier attempt
        for err in getattr(result, "errors", []):
            tier = err.tier
            label = {1: "parser", 2: "lexer", 3: "regex"}.get(tier, f"tier{tier}")
            lines.append(
                f"Tier {tier} ({label}): FAILED after {err.timing_ms:.1f}ms "
                f"— {err.error_type}: {err.message}"
            )

        tier_used = getattr(result, "tier_used", 0)
        timing = getattr(result, "timing_ms", 0.0)
        sym_count = getattr(result, "symbol_count", 0)
        includes = getattr(result, "includes", [])
        label = {1: "parser", 2: "lexer", 3: "regex"}.get(tier_used, f"tier{tier_used}")
        lines.append(
            f"Tier {tier_used} ({label}): OK — "
            f"{sym_count} symbols, {len(includes)} includes in {timing:.1f}ms"
        )

        errors = getattr(result, "errors", [])
        if errors:
            lines.append(f"Result:   DEGRADED (tier {tier_used} of 3)")
        else:
            lines.append(f"Result:   OK (tier {tier_used})")

        self._logger.debug("\n".join(lines))

    def trace_mcp_call(
        self,
        tool_name: str,
        inputs: Dict[str, Any],
        output: Optional[str],
        duration_ms: float,
        error: Optional[str] = None,
    ) -> None:
        """Log an MCP tool invocation.

        Args:
            tool_name: Name of the MCP tool.
            inputs: Tool input arguments.
            output: JSON string result (truncated if large).
            duration_ms: Execution duration in milliseconds.
            error: Error message if the tool failed.
        """
        lines: List[str] = []
        lines.append("")
        lines.append(f"=== MCP TOOL === [{time.strftime('%Y-%m-%d %H:%M:%S')}]")
        lines.append(f"Tool:     {tool_name}")
        lines.append(f"Input:    {_traced_text(inputs)}")
        lines.append(f"Duration: {duration_ms:.0f}ms")

        if error:
            lines.append(f"Error:    {error}")
        elif output is not None:
            total_bytes = len(output)
            if total_bytes > self._MAX_OUTPUT_LEN:
                truncated = output[: self._MAX_OUTPUT_LEN]
                lines.append(
                    f"Output:   {truncated} [... truncated, {total_bytes} total bytes]"
                )
            else:
                lines.append(f"Output:   {output} [{total_bytes} bytes]")

        self._logger.debug("\n".join(lines))

    def trace_lsp_request(
        self,
        method: str,
        filepath: str,
        position: Optional[str] = None,
        word: Optional[str] = None,
        source: Optional[str] = None,
        result_summary: Optional[str] = None,
        status: str = "ok",
        call_id: str = "",
    ) -> None:
        """Log an LSP feature request and response.

        Args:
            method: LSP method name (e.g. ``textDocument/hover``).
            filepath: File being queried.
            position: Cursor position string (e.g. ``"42:15"``).
            word: Word at cursor.
            source: Which data path produced the result.
            result_summary: Short description of the result.
            status: Outcome status (e.g. ``ok``, ``empty``, ``degraded``, ``error``).
            call_id: Optional correlation id for linking tool/lsp events.
        """
        lines: List[str] = []
        lines.append("")
        lines.append(f"=== LSP REQUEST === [{time.strftime('%Y-%m-%d %H:%M:%S')}]")
        lines.append(f"Method:   {method}")

        loc_parts = [os.path.basename(filepath)]
        if position:
            loc_parts.append(position)
        lines.append(f"File:     {':'.join(loc_parts)}")

        if word:
            lines.append(f'Word:     "{word}"')
        if source:
            lines.append(f"Source:   {source}")
        lines.append(f"Status:   {status}")
        if result_summary:
            lines.append(f"Result:   {result_summary}")
        else:
            lines.append("Result:   (none)")

        self._logger.debug("\n".join(lines))

        try:
            from ivy_lsp.infra.observability.core import get_call_id
            from ivy_lsp.infra.observability.session import get_session_logger

            # Not `request`: the request rows are request_start/request_end, and
            # this trace carries the running request's call id to join them
            # (ivy-lsp-performance 14, P1).
            get_session_logger().log_event(
                channel="lsp",
                event_type="request_trace",
                name=method,
                status=status,
                call_id=call_id or get_call_id(),
                payload={
                    "filepath": filepath,
                    "position": position,
                    "word": word,
                    "source": source,
                    "result_summary": result_summary,
                },
            )
        except (OSError, TypeError, ValueError):
            # Observability logging must never affect LSP behavior.
            pass


# --- Debug Tracer Singleton ---

_tracer: Optional[DebugTracer] = None


def get_tracer() -> Optional[DebugTracer]:
    """Return the global DebugTracer, or ``None`` when tracing is disabled."""
    return _tracer


def init_tracer(
    workspace_root: Optional[str] = None,
    log_path: Optional[str] = None,
) -> Optional[DebugTracer]:
    """Initialize the global DebugTracer and return it.

    Only the trace file's owner can read it: it holds what tools were asked and
    what they answered.

    Args:
        workspace_root: Used to generate a deterministic log filename.
        log_path: Explicit path override (from ``IVY_LSP_DEBUG_LOG_PATH``).

    Returns:
        The tracer, or ``None`` when its file cannot be opened: a WARNING says
        so and tracing stays off.
    """
    global _tracer

    in_shared_folder = False
    if log_path is None:
        from ivy_lsp.infra.observability.session import (
            get_session_id,
            resolve_session_log_dir,
        )

        # An unresolved session names no directory (journal map ticket 11,
        # ruling 4): the trace goes to the workspace-keyed file below.
        session_id = get_session_id()
        if session_id is not None:
            try:
                session_dir = resolve_session_log_dir(
                    session_id,
                    workspace_root=workspace_root,
                )
                make_private_folder(session_dir)
                log_path = str(session_dir / "debug-trace.log")
            except (OSError, TypeError, ValueError):
                log_path = None
        if log_path is None:
            # Generate deterministic filename from workspace root
            key = (workspace_root or "default").encode()
            h = hashlib.sha256(key).hexdigest()[:8]
            # One fixed path per workspace, so the trace is found again after a
            # restart. Others on the machine can foresee it, so the file is opened
            # only when it is this user's own.
            log_path = f"/tmp/ivy-lsp-debug-{h}.log"  # nosec B108
            in_shared_folder = True

    try:
        _tracer = DebugTracer(log_path, in_shared_folder=in_shared_folder)
    except OSError as exc:
        _tracer = None
        logger.warning(
            "Debug trace file %s cannot be opened (%s: %s); tracing is off",
            log_path,
            type(exc).__name__,
            exc,
        )
    return _tracer


def reset_tracer() -> None:
    """Drop the global DebugTracer and close its log file (for tests)."""
    global _tracer
    if _tracer is not None:
        for h in _tracer._logger.handlers[:]:
            _tracer._logger.removeHandler(h)
            h.close()
    _tracer = None


# --- Tool Trace Helpers ---


def _traced_text(value: Any) -> Optional[str]:
    """Return the text the trace shows for a tool's input, result or error.

    A dict is written as JSON, a value JSON does not know as its ``str``. A dict
    JSON cannot write even so (a tuple as a key, a dict that holds itself), and
    any other value, is written as its own ``str``. A value whose text cannot be
    made is named by its type: tracing never fails the call it traces.
    """
    if value is None or isinstance(value, str):
        return value
    try:
        if isinstance(value, dict):
            try:
                return json.dumps(value, default=str)
            except (TypeError, ValueError):
                pass
        return str(value)
    except Exception as exc:
        name = type(value).__name__
        logger.warning("Trace: no text for a %s (%s)", name, type(exc).__name__)
        return f"<{name} that cannot be written>"


class ToolTraceContext:
    """Lightweight start/end tracing for MCP tools.

    Usage::

        _tc = ToolTraceContext("ivy_verify", {"path": p})
        ...
        return _tc.finish(result_json)
    """

    __slots__ = ("_tool_name", "_inputs", "_t0", "_tracer")

    def __init__(self, tool_name: str, inputs: Dict[str, Any]) -> None:
        """Start tracing a tool call; call :meth:`finish` with the result."""
        self._tool_name = tool_name
        self._inputs = inputs
        self._tracer = get_tracer()
        self._t0 = time.monotonic() if self._tracer else 0.0

    def _record(self, result: Any, error: Optional[str] = None) -> None:
        """Record the trace if a tracer is active."""
        if self._tracer is not None:
            elapsed = (time.monotonic() - self._t0) * 1000
            self._tracer.trace_mcp_call(
                tool_name=self._tool_name,
                inputs=self._inputs,
                output=_traced_text(result),
                duration_ms=elapsed,
                error=error,
            )

    def finish(self, result: Any) -> Any:
        """Log the tool result and return it unchanged (passthrough)."""
        self._record(result)
        return result


@contextmanager
def trace_tool(
    tool_name: str,
    inputs: Dict[str, Any],
) -> Generator[List[Any], None, None]:
    """Context manager for tracing MCP tool calls.

    Usage::

        with trace_tool("ivy_verify", {"path": p}) as holder:
            result_json = do_work()
            holder[0] = result_json
            return result_json

    The holder is a single-element list: ``[None]``.  Set ``holder[0]``
    to the result string before exiting the ``with`` block.
    """
    tracer = get_tracer()
    if tracer is None:
        # No-op: yield and return
        holder: List[Any] = [None]
        yield holder
        return

    holder = [None]
    t0 = time.monotonic()
    error_msg: Optional[str] = None
    try:
        yield holder
    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {_traced_text(exc)}"
        raise
    finally:
        elapsed = (time.monotonic() - t0) * 1000
        tracer.trace_mcp_call(
            tool_name=tool_name,
            inputs=inputs,
            output=_traced_text(holder[0]),
            duration_ms=elapsed,
            error=error_msg,
        )
