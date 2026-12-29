"""Repairs of two faults of pygls 2.x.

Applied at import time, on every 2.x version. A repair whose code in pygls does
not look as expected is not applied, and a warning names what differs.
"""

import functools
import inspect
from concurrent.futures import InvalidStateError
from typing import Any

from ivy_lsp.infra.observability import get_logger

logger = get_logger(__name__)

# Set on a method this module made, so that a second call does not wrap it again.
_REPAIRED = "_ivy_lsp_repaired"


def _differences(
    protocol: type,
    method: str,
    uses: tuple[str, ...],
    parameters: tuple[str, ...] | None = None,
) -> list[str]:
    """Say how a method of pygls differs from the one a repair was written for.

    Args:
        protocol: pygls's JSON-RPC protocol class.
        method: The method's name.
        uses: The attributes its code must name.
        parameters: Its parameters' names, in order; None leaves them unread.

    Returns:
        One phrase for each difference; none when the method looks as expected.
    """
    where = f"{protocol.__name__}.{method}"
    function = getattr(protocol, method, None)
    if not inspect.isfunction(function):
        return [f"{where} is not a function"]
    found = []
    taken = tuple(inspect.signature(function).parameters)
    if parameters is not None and taken != parameters:
        found.append(
            f"{where} takes ({', '.join(taken)}), not ({', '.join(parameters)})"
        )
    unused = [name for name in uses if name not in function.__code__.co_names]
    if unused:
        found.append(f"{where} does not use {', '.join(unused)}")
    return found


def _patch_pygls_cancelled_future() -> list[str]:
    """Work around a pygls fault: responses to cancelled futures crash.

    pygls._handle_response() calls future.set_result() without checking
    future.cancelled(), so a late response to a timed-out or cancelled
    request raises InvalidStateError.  This wraps the method to suppress
    that harmless race.

    Returns:
        What does not look as expected in pygls, which is then left as it is;
        nothing when the repair is in place.
    """
    from pygls.protocol.json_rpc import JsonRPCProtocol

    _original: Any = getattr(JsonRPCProtocol, "_handle_response", None)
    if hasattr(_original, _REPAIRED):
        return []
    found = _differences(
        JsonRPCProtocol,
        "_handle_response",
        uses=("_request_futures", "set_exception", "set_result"),
        parameters=("self", "msg_id", "result", "error"),
    )
    if found:
        return found

    @functools.wraps(_original)
    def _safe_handle_response(self, msg_id, result=None, error=None):
        try:
            _original(self, msg_id, result, error)
        except InvalidStateError:
            logger.debug("Ignoring response to cancelled/completed request %s", msg_id)

    setattr(_safe_handle_response, _REPAIRED, True)
    JsonRPCProtocol._handle_response = _safe_handle_response  # type: ignore[assignment]
    return []


class _ClosedPipeGuardWriter:
    """Proxy that swallows writes once the pipe is dead, and says so once.

    When the LSP client disconnects, the stdout pipe closes and
    ``BufferedWriter.write()`` raises ``ValueError`` or
    ``BrokenPipeError``.  pygls's ``_send_data()`` catches
    ``BrokenPipeError`` but logs it at ERROR level with a full
    traceback before re-raising --- producing noisy shutdown output.
    It reports any other error, such as ``ValueError`` or another
    ``OSError``, to the client by a new message.  That write fails too,
    so it logs a traceback for each until Python's recursion limit.

    This guard replaces that noise by one line: on the first write failure
    it marks the pipe as dead, logs the error's type and text at INFO, fires
    an ``on_pipe_break`` callback to signal background threads (indexer,
    bulk analysis, compiler), and returns ``len(data)`` as if the write
    succeeded.  All subsequent writes are silently swallowed.

    The server still shuts down cleanly via the stdin-EOF path: when
    the client disconnects, stdin closes, the read loop exits, and
    pygls calls ``shutdown()`` in its ``finally`` block.  When only the
    output is lost, the server runs on until its stdin closes or its
    parent process ends.
    """

    __slots__ = ("_inner", "_dead", "_on_pipe_break")

    def __init__(self, inner, on_pipe_break=None):
        self._inner = inner
        self._dead = False
        self._on_pipe_break = on_pipe_break

    def write(self, data):
        if self._dead:
            return len(data)
        try:
            return self._inner.write(data)
        except (ValueError, BrokenPipeError, OSError) as error:
            if self._dead:  # another write failed while this one was under way
                return len(data)
            # Before the log call: the editor's log handler sends the line through
            # this same writer.
            self._dead = True
            logger.info(
                "Writing to the client failed (%s: %s); nothing more is sent to it",
                type(error).__name__,
                error,
            )
            if self._on_pipe_break is not None:
                try:
                    self._on_pipe_break()
                except Exception:
                    logger.debug("pipe-break callback failed", exc_info=True)
            return len(data)

    def close(self):
        self._inner.close()

    def __getattr__(self, name):
        return getattr(self._inner, name)


def _patch_pygls_closed_pipe() -> list[str]:
    """Wrap ``set_writer`` so the writer is guarded against closed-pipe ValueError.

    Returns:
        What does not look as expected in pygls, which is then left as it is;
        nothing when the repair is in place.
    """
    from pygls.protocol.json_rpc import JsonRPCProtocol

    _original_set_writer: Any = getattr(JsonRPCProtocol, "set_writer", None)
    if hasattr(_original_set_writer, _REPAIRED):
        return []
    found = [
        *_differences(
            JsonRPCProtocol,
            "set_writer",
            uses=("writer",),
            parameters=("self", "writer", "include_headers"),
        ),
        # The guard stands in for the writer this calls.
        *_differences(JsonRPCProtocol, "_send_data", uses=("writer", "write")),
        # The guard finds the server's stop events through this attribute.
        *_differences(JsonRPCProtocol, "__init__", uses=("_server",)),
    ]
    if found:
        return found

    @functools.wraps(_original_set_writer)
    def _guarded_set_writer(self, writer, include_headers=True):
        def _on_pipe_break():
            srv = getattr(self, "_server", None)
            if srv is None:
                return
            for ev in (
                getattr(srv, "shutdown_event", None),
                getattr(srv, "bulk_analysis_cancel", None),
            ):
                if ev is not None:
                    ev.set()
            indexer = getattr(srv, "indexer", None)
            if indexer is not None:
                indexer.request_stop()
            compiler = getattr(srv, "compiler_manager", None)
            if compiler is not None:
                try:
                    compiler.shutdown()
                except Exception:
                    logger.debug(
                        "compiler shutdown failed during pipe break", exc_info=True
                    )

        _original_set_writer(
            self,
            _ClosedPipeGuardWriter(writer, _on_pipe_break),
            include_headers,
        )

    setattr(_guarded_set_writer, _REPAIRED, True)
    JsonRPCProtocol.set_writer = _guarded_set_writer  # type: ignore[assignment]
    return []


def apply_patches() -> None:
    """Repair pygls, on every 2.x version, where its code looks as expected.

    Each repair is judged alone. Where pygls looks different it is left as it is,
    and a warning names the difference. A repair in place is not applied again.
    """
    try:
        from importlib.metadata import version as _meta_version

        import pygls as _pygls_mod

        _pygls_ver = getattr(_pygls_mod, "__version__", None) or _meta_version("pygls")
    except ImportError:
        logger.debug("pygls not installed or version unavailable, patches skipped")
        return
    if not _pygls_ver.startswith("2."):
        return
    for _name, _patch in (
        ("cancelled_future", _patch_pygls_cancelled_future),
        ("closed_pipe_guard", _patch_pygls_closed_pipe),
    ):
        try:
            _found = _patch()
        except Exception:
            logger.warning(
                "pygls %s: the %s repair failed", _pygls_ver, _name, exc_info=True
            )
            continue
        if _found:
            logger.warning(
                "pygls %s: the %s repair is not applied: %s",
                _pygls_ver,
                _name,
                "; ".join(_found),
            )
        else:
            logger.debug("pygls %s: the %s repair is in place", _pygls_ver, _name)


# Apply patches at import time (matches original server.py behaviour).
apply_patches()
