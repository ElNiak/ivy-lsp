"""Entry point for running the Ivy Language Server.

Supports three modes:
  - Default:     LSP over stdio + MCP HTTP sidecar (unified process)
  - --mcp:       Standalone MCP server over stdio
  - --lsp-only:  LSP over stdio without MCP sidecar
"""

# First: an interpreter older than the engine's floor exits here, with one line
# that says why, before any other import of this module runs.
import ivy_lsp.python_floor  # noqa: F401  isort:skip
import atexit
import contextlib
import functools
import gc
import logging
import os
import queue
import signal
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Iterable, NamedTuple

from ivy_lsp.core.staging.flat import drain_staging_dirs
from ivy_lsp.infra.engine_code import LIVE_FALLBACK, running_engine
from ivy_lsp.infra.observability import (
    LogCategory,
    apply_subsystem_levels,
    call_context,
    enable_package_instrumentation,
    log_phase,
)
from ivy_lsp.infra.observability.footprint import (
    start_footprint_sampler,
    write_exit_footprint,
)
from ivy_lsp.infra.observability.profile import (
    PROFILE_ENV,
    ProfileRefused,
    save_active,
    start_server_profile,
)
from ivy_lsp.infra.utils.async_subprocess import (
    kill_all_registered,
    kill_multiprocessing_children,
    starts_a_command_here,
)
from ivy_lsp.infra.utils.child_python import leave_the_start_folder
from ivy_lsp.infra.utils.private_files import (
    PrivateRotatingFileHandler,
    make_private_folder,
)
from ivy_lsp.infra.utils.shared_folder import OwnRotatingFileHandler
from ivy_lsp.mcp.client import set_sidecar_port
from ivy_lsp.mcp.sdk_requirement import UnusableMcpError
from ivy_lsp.mcp.sidecar import _remove_port_file


def _fixed_params_hook(obj: dict, cls: type) -> Any:
    """Structure hook that handles optional ``params`` per JSON-RPC 2.0.

    pygls 2.0.1 ships a ``_params_field_structure_hook`` that crashes when
    the incoming JSON-RPC message omits the ``params`` field (which the
    JSON-RPC 2.0 spec explicitly allows).  This replacement sets
    ``params=None`` when the field is absent so that
    ``JsonRPCRequestMessage`` / ``JsonRPCNotification`` can be constructed.
    """
    from pygls.protocol import _dict_to_object

    if "params" in obj:
        obj["params"] = _dict_to_object(obj["params"])
    else:
        obj["params"] = None
    return cls(**obj)


def _patch_pygls_converter(server: Any) -> None:
    """Re-register structure hooks on *server*'s protocol converter."""
    from pygls.protocol.json_rpc import JsonRPCNotification, JsonRPCRequestMessage

    converter = server.protocol._converter
    converter.register_structure_hook(JsonRPCRequestMessage, _fixed_params_hook)
    converter.register_structure_hook(JsonRPCNotification, _fixed_params_hook)


def _setup_log_rotation() -> str | None:
    """Add a rotating file handler for MCP/LSP server logs.

    Writes to the session log directory when available, falling back to
    ``/tmp/ivy-lsp.log``.  Returns the resolved log path, or None when that file
    cannot be opened: one WARNING says so and the server logs to stderr alone.
    Only the file's owner can read it. The two names in a temporary folder can be
    foreseen by other users, so a link or another user's file there is not opened.

    The launcher (``start-ivy-server.sh``) normally names the file and hands
    it over as ``IVY_LSP_LOG_FILE``. A spawn that carries no environment --
    Serena's ``IvyLanguageServer`` -- reaches the fallback, which names the
    file as the launcher would, ``ivy-<mode>-<ts>-<pid>.log`` in the resolved
    session directory, so every session directory reads the same way (journal
    map ticket 10's landing assumption, landed by 18; it was ``ivy-lsp.log``
    until 2026-09-22). A process whose session is unresolved names no session
    directory at all (ticket 11, ruling 4) and logs to
    ``<tempdir>/ivy-lsp-<pid>.log`` instead.

    Env vars:
      - ``IVY_LSP_LOG_FILE``: log path (overrides session-aware resolution)
      - ``IVY_LSP_LOG_MAX_BYTES``: max bytes per file (default 10 MB)
      - ``IVY_LSP_LOG_BACKUP_COUNT``: rotated backup count (default 3)
    """
    log = logging.getLogger(__name__)
    log_path = os.environ.get("IVY_LSP_LOG_FILE", "")
    handler_type = PrivateRotatingFileHandler
    if not log_path:
        try:
            from ivy_lsp.infra.observability.session import (
                get_session_id,
                resolve_session_log_dir,
            )

            session_id = get_session_id()
            if session_id is None:
                log_path = os.path.join(
                    tempfile.gettempdir(), f"ivy-lsp-{os.getpid()}.log"
                )
                handler_type = OwnRotatingFileHandler
            else:
                session_dir = resolve_session_log_dir(session_id)
                make_private_folder(session_dir)
                log_path = str(session_dir / _launcher_style_log_name())
        except Exception as exc:
            # The last resort: the steps above failed, so the name depends on
            # nothing. Others on the machine can foresee it, so the file is opened
            # only when it is this user's own.
            log_path = "/tmp/ivy-lsp.log"  # nosec B108
            handler_type = OwnRotatingFileHandler
            log.warning(
                "Session log path resolution failed (%s: %s); trying %s",
                type(exc).__name__,
                exc,
                log_path,
            )
    try:
        max_bytes = int(os.environ.get("IVY_LSP_LOG_MAX_BYTES", str(10 * 1024 * 1024)))
    except (ValueError, TypeError):
        max_bytes = 10 * 1024 * 1024
    try:
        backup_count = int(os.environ.get("IVY_LSP_LOG_BACKUP_COUNT", "3"))
    except (ValueError, TypeError):
        backup_count = 3
    try:
        handler = handler_type(
            log_path,
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )
    except OSError as exc:
        log.warning(
            "Log file %s cannot be opened (%s: %s); logging to stderr alone",
            log_path,
            type(exc).__name__,
            exc,
        )
        return None
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(name)s %(levelname)s: %(message)s")
    )
    logging.getLogger().addHandler(handler)
    return log_path


def _launcher_style_log_name() -> str:
    """The log file name the launcher would have chosen for this process.

    ``ivy-<mode>-<ts>-<pid>.log``: ``mode`` is ``mcp`` under ``--mcp`` and
    ``lsp`` otherwise, ``ts`` is ``%Y-%m-%dT%H%M%S`` as the launcher formats
    it, ``pid`` is this process.
    """
    mode = "mcp" if "--mcp" in sys.argv else "lsp"
    return f"ivy-{mode}-{time.strftime('%Y-%m-%dT%H%M%S')}-{os.getpid()}.log"


def _overwrite_pid_file() -> str | None:
    """Overwrite the PID file with the current Python process PID.

    The bash launcher (start-ivy-server.sh) writes the uvx wrapper PID.
    After exec, uvx spawns the Python ivy_lsp process as a child, so the
    tracked PID goes stale when uvx exits. This overwrites with the real PID.

    A file that names a process no longer running is reclaimed with an INFO
    line (engine-landing ticket 43, ruling 3).

    Returns the PID file path (for reuse by the caller), or None.
    """
    pid_path = os.environ.get("IVY_PID_FILE")
    if not pid_path:
        return None
    log = logging.getLogger(__name__)
    stale_pid = _dead_pid_in(pid_path)
    if stale_pid is not None:
        log.info(
            "Reclaimed stale PID file %s (PID %d was not running)", pid_path, stale_pid
        )
    try:
        with open(pid_path, "w") as f:
            f.write(str(os.getpid()))
    except OSError as exc:
        log.debug("PID file overwrite failed: %s", exc)
    return pid_path


def _dead_pid_in(pid_path: str) -> int | None:
    """Return the PID *pid_path* holds when that process is not running.

    Args:
        pid_path: The PID file to read.

    Returns:
        The PID when signalling it raises ``ProcessLookupError``; None when
        the file is missing, unreadable or unparseable, the PID is not
        positive, or the process exists (``PermissionError`` included: it is
        alive, only not ours).
    """
    try:
        with open(pid_path) as f:
            pid = int(f.read().strip())
    except (OSError, ValueError):
        return None
    if pid <= 0:
        return None
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return pid
    except (OSError, OverflowError):
        # PermissionError: alive, only not ours. OverflowError: not a pid_t.
        return None
    return None


def _unlink_quietly(path: str) -> None:
    """Remove *path*, ignoring any ``OSError``; never logs (signal-safe)."""
    try:
        os.unlink(path)
    except OSError:
        pass


def _cleanup_and_exit(actions: list[Callable[[], Any]], exit_code: int) -> None:
    """End subprocesses and pool workers, run the cleanup actions, and terminate.

    An experiment of ``ivy_iut_test`` is only asked to end, and cleans up after this
    process is gone (:func:`kill_all_registered`). All others are killed.

    Uses os._exit() to avoid the threading deadlock that occurs when
    SystemExit is raised during interpreter finalization. Avoids
    logging.shutdown() which can itself deadlock if a daemon thread
    holds a logging lock when the signal arrives.

    ``os._exit`` also skips the ``concurrent.futures`` exit hook, so the
    ``multiprocessing`` children (index pool workers, the compile worker) are
    killed here; a pool running at exit was otherwise left behind as orphans.

    The ``finally`` makes the exit unconditional: whatever
    ``kill_all_registered`` or an action raises, the process still ends with
    *exit_code*. The signal handler and the parent watchdog end through here
    with the shared actions list, which therefore may not log. The clean end
    (``end_cleanly``) ends through here too, with that list followed by its
    own actions; only its last one logs.

    A profiled run's profile is saved in that ``finally``, after everything it
    should cover and just before ``os._exit``, which it can never prevent
    (ivy-lsp-performance ticket 13).

    The process's exit footprint row is written first, before the kills, so
    it counts the living children (ivy-lsp-performance 14, constraint 1); it
    takes no lock and does not log.

    Args:
        actions: Zero-argument callables run in order: the removals of the
            PID file and the sidecar's port files, which ``_main_impl`` keeps
            appending after the handler is registered, and, at the clean end,
            ``end_cleanly``'s own actions after them.
        exit_code: The process exit status.
    """
    try:
        write_exit_footprint()
        kill_all_registered()
        kill_multiprocessing_children()
        for action in actions:
            action()
    finally:
        try:
            save_active()
        finally:
            os._exit(exit_code)


# The longest the clean end waits for one logging handler's lock. Nothing is
# waited on at the clean end, so a thread may be mid-emit and hold one.
_HANDLER_LOCK_TIMEOUT_S = 1.0


class HandlerCloseResult(NamedTuple):
    """The handlers ``close_log_handlers`` left open.

    Attributes:
        skipped: Handlers whose lock was not taken in time.
        failed: Handlers whose flush or close raised.
    """

    skipped: list[logging.Handler]
    failed: list[logging.Handler]


def close_log_handlers(
    handlers: Iterable[logging.Handler | None] | None = None,
    *,
    lock_timeout_s: float = _HANDLER_LOCK_TIMEOUT_S,
) -> HandlerCloseResult:
    """Flush and close logging handlers, waiting a bounded time for each lock.

    ``logging.shutdown()`` makes the same walk but takes each handler's lock
    with no bound. Here a handler whose lock is not taken within
    *lock_timeout_s* is skipped. As there, a handler whose ``flushOnClose``
    is false is closed without a flush. ``Handler.close`` still takes the
    logging module's own lock with no bound; logging's configuration calls
    (``getLogger``, ``setLevel``, ``addHandler``/``removeHandler``,
    ``Handler.close``) hold it briefly.

    Args:
        handlers: The handlers to flush and close; None means every handler
            ``logging.shutdown()`` would close, most recently created first.
        lock_timeout_s: The longest wait for one handler's lock, in seconds.

    Returns:
        The handlers skipped because their lock was not taken in time, and
        those whose flush or close raised.
    """
    if handlers is None:
        # The weak references logging.shutdown walks, one per live handler.
        handlers = [ref() for ref in reversed(logging._handlerList[:])]
    result = HandlerCloseResult(skipped=[], failed=[])
    for handler in handlers:
        if handler is None:
            continue
        lock = handler.lock
        if lock is not None and not lock.acquire(timeout=lock_timeout_s):
            result.skipped.append(handler)
            continue
        try:
            if getattr(handler, "flushOnClose", True):
                handler.flush()
            handler.close()
        except (OSError, ValueError):
            # As in logging.shutdown: the stream was closed under the handler.
            # The caller names it; the other handlers are still closed.
            result.failed.append(handler)
        finally:
            if lock is not None:
                lock.release()
    return result


def _write_last_line_and_close_logs(
    how: str,
    exit_code: int,
    started: float,
    close_handlers: Callable[[], HandlerCloseResult],
) -> None:
    """Write the clean end's one last log line, then close the log handlers.

    The LSP notification handler is removed first: it writes to stdout, which
    the client has closed or pygls closed on ``exit``. A handler left open is
    named in one line written straight to fd 2, since logging is closed by
    then.

    Args:
        how: How the server ended, as the line names it.
        exit_code: The exit status the line names.
        started: ``time.perf_counter()`` when the cleanup began.
        close_handlers: Flushes and closes the remaining logging handlers.
    """
    from ivy_lsp.lsp.lsp_log_handler import LspLogHandler

    root = logging.getLogger()
    for handler in list(root.handlers):
        if isinstance(handler, LspLogHandler):
            root.removeHandler(handler)
    cleanup_ms = round((time.perf_counter() - started) * 1000)
    log_phase(
        logging.getLogger("ivy_lsp"),
        category=LogCategory.MILESTONE,
        phase="shutdown",
        message=(
            f"Server ended cleanly ({how}, PID={os.getpid()}); exit code "
            f"{exit_code} after {cleanup_ms} ms of cleanup"
        ),
        data={"path": how, "exit_code": exit_code, "cleanup_ms": cleanup_ms},
        level=logging.INFO,
    )
    left_open = close_handlers()
    if left_open.skipped or left_open.failed:

        def _names(handlers: list[logging.Handler]) -> str:
            return ", ".join(type(h).__name__ for h in handlers) or "none"

        os.write(
            2,
            (
                "[SHUTDOWN] Log handlers left open at the clean end: lock not "
                f"taken: {_names(left_open.skipped)}; close failed: "
                f"{_names(left_open.failed)}\n"
            ).encode(),
        )


def end_cleanly(
    actions: list[Callable[[], Any]],
    exit_notified: bool,
    *,
    drain_staging: Callable[[], Any] = drain_staging_dirs,
    close_handlers: Callable[[], HandlerCloseResult] = close_log_handlers,
) -> None:
    """End the server after pygls returned from ``start_io``; never returns.

    Runs, in order, what ``_cleanup_and_exit`` runs for *actions*, then the
    staging drain, then the last log line and the handler close, and ends
    with ``os._exit(0)``. Work still running after pygls returned is not
    waited on. An action that raises ends the cleanup there: the actions
    after it, the drain and the last line are skipped, and ``os._exit(0)``
    still runs.

    Args:
        actions: The shared cleanup actions the signal path also runs; they
            are copied, never appended to.
        exit_notified: Whether the client's ``exit`` notification ended the
            server; otherwise its input ended.
        drain_staging: Removes the staging directories.
        close_handlers: Flushes and closes the logging handlers.
    """
    exit_code = 0
    how = "the exit notification" if exit_notified else "end of input"
    started = time.perf_counter()
    _cleanup_and_exit(
        [
            *actions,
            drain_staging,
            functools.partial(
                _write_last_line_and_close_logs,
                how,
                exit_code,
                started,
                close_handlers,
            ),
        ],
        exit_code,
    )


def _make_signal_handler(
    cleanup_and_exit: Callable[[int], None],
    leave_to_the_watchdog: Callable[[int], None],
) -> Callable[[int, Any], None]:
    """Build the one handler ``_main_impl`` registers for the signals that end it.

    The handler writes one line tagged with the signal's name straight to
    fd 2, then hands over to *cleanup_and_exit* with ``128 + signum``.
    ``os.write`` is unbuffered: a buffered ``sys.stderr.write`` here raised
    ``RuntimeError: reentrant call`` when a signal interrupted another write
    to the same stream, and the process stayed alive until SIGKILL. Logging
    calls can deadlock here, so none are made.

    There is deliberately no ``except``: the ``finally`` runs whatever the
    write raises, and *cleanup_and_exit* never returns, so nothing leaves the
    handler that way (engine-landing ticket 43, ruling 2).

    A signal can interrupt this thread while it starts a command that runs and is
    not registered yet. The handler then returns, so that the start goes on, and
    the watchdog's thread ends the server; that waits for the start, but not long
    (:func:`kill_all_registered`). A write that fails there, on a terminal that is
    gone say, is dropped: its error would leave the handler and break the start off.

    Args:
        cleanup_and_exit: Called with the exit code; expected never to return.
        leave_to_the_watchdog: Called with the exit code to have another thread end
            the server. It must be safe to call twice at once on one thread.

    Returns:
        A handler to pass to ``signal.signal``.
    """

    def _say_so(signum: int) -> None:
        os.write(
            2,
            f"[{signal.Signals(signum).name}] Server received signal {signum} "
            f"(PID={os.getpid()}). Shutting down.\n".encode(),
        )

    def _signal_handler(signum: int, frame: Any) -> None:
        if starts_a_command_here():
            with contextlib.suppress(OSError):
                _say_so(signum)
            leave_to_the_watchdog(128 + signum)
            return
        try:
            _say_so(signum)
        finally:
            cleanup_and_exit(128 + signum)

    return _signal_handler


# The largest third threshold ``gc.set_threshold`` accepts: CPython 3.11 parses
# each threshold as a C ``int``, and one more raises ``OverflowError``.
_C_INT_MAX = 2**31 - 1


def stop_full_collections(log: logging.Logger) -> tuple[int, int, int]:
    """Put the third collection threshold out of reach, for this process's life.

    A full collection walks the whole heap with the GIL held, so on a large
    workspace it stops every thread for tens of seconds (engine-landing ticket
    369, rulings 4 and 6-7). CPython starts one only after this many
    generation-1 collections; at the largest accepted value that count is never
    reached, so no full collection starts. The two younger thresholds are kept,
    and nothing calls ``gc.collect()``. The Language Server branch of
    ``_main_impl`` calls this first; the ``--mcp`` server and the deep index's
    workers keep CPython's defaults (ruling 3).

    Args:
        log: The logger that gets one INFO line stating the three thresholds.

    Returns:
        The three thresholds, read back after setting them.
    """
    young, middle, _ = gc.get_threshold()
    gc.set_threshold(young, middle, _C_INT_MAX)
    thresholds = gc.get_threshold()
    log.info(
        "[GC] Automatic full collections off for this Language Server: "
        "thresholds (%d, %d, %d)",
        *thresholds,
    )
    return thresholds


def main():
    """Start the Ivy Language Server in LSP, MCP, or unified mode."""
    startup_t0 = time.perf_counter()
    leave_the_start_folder()
    startup_call_id = f"startup-{os.getpid()}"
    with call_context(startup_call_id):
        _main_impl(startup_t0)


def _main_impl(startup_t0: float) -> None:
    """Internal startup implementation with correlation context attached."""
    log_level = os.environ.get("IVY_LSP_LOG_LEVEL", "INFO").upper()
    logging.basicConfig(
        stream=sys.stderr,
        level=getattr(logging, log_level, logging.INFO),
        format="%(asctime)s %(name)s %(levelname)s: %(message)s",
    )
    # Subcommand dispatch: index, detect — lightweight CLI commands that
    # don't need log rotation, debug tracing, or signal handling.
    if len(sys.argv) > 1 and sys.argv[1] == "index":
        from ivy_lsp.lsp.index_builder import cli_index

        sys.exit(cli_index(sys.argv[2:]))

    if len(sys.argv) > 1 and sys.argv[1] == "detect":
        import json

        from ivy_lsp.core.workspace.context import WorkspaceContext

        start = sys.argv[2] if len(sys.argv) > 2 else os.getcwd()
        print(json.dumps(WorkspaceContext.detect(start), indent=2))
        sys.exit(0)

    # --- Full server setup below (LSP/MCP modes only) ---
    log = logging.getLogger("ivy_lsp")

    # One id per process, pinned before anything names a file after it
    # (journal map ticket 11, ruling 3; landed by 19). The launcher passes it
    # down as IVY_SESSION_ID; a spawn with no environment -- Serena's
    # IvyLanguageServer -- resolves it here, in the one written order.
    from ivy_lsp.infra.observability.session import (
        get_session_id_with_source,
        pin_session_id,
    )

    session_id, session_source = get_session_id_with_source()
    pin_session_id(session_id, source=session_source)

    # Add rotating file handler to prevent unbounded log growth
    resolved_log_path = _setup_log_rotation()

    # Demote stderr to WARNING since the rotating file is the primary log sink.
    # Without this, every log line appears twice (stderr + file) when the MCP
    # process's stderr is redirected to the same log destination. With no file,
    # stderr is the only sink and keeps its level.
    for _h in logging.getLogger().handlers:
        if (
            resolved_log_path is not None
            and isinstance(_h, logging.StreamHandler)
            and not isinstance(_h, logging.FileHandler)
            and getattr(_h, "stream", None) is sys.stderr
        ):
            _h.setLevel(logging.WARNING)
            break

    if resolved_log_path is not None:
        log_phase(
            log,
            category=LogCategory.MILESTONE,
            phase="startup",
            message="Rotating log configured",
            data={"log_file": resolved_log_path},
            level=logging.INFO,
        )
    log_phase(
        log,
        category=LogCategory.MILESTONE,
        phase="startup",
        message=(
            f"Session id pinned: {session_id} (source: {session_source})"
            if session_id is not None
            else "Session id unresolved; no session directory, no session events"
        ),
        data={"session_id": session_id, "source": session_source},
        level=logging.INFO if session_id is not None else logging.WARNING,
    )
    # Which engine code this server runs, as the launcher handed it; a failed
    # snapshot export is said loudly.
    engine = running_engine()
    log_phase(
        log,
        category=LogCategory.MILESTONE,
        phase="startup",
        message=engine.startup_message(),
        data=engine.as_dict(),
        level=logging.WARNING if engine.mode == LIVE_FALLBACK else logging.INFO,
    )

    # Initialize debug tracer if enabled
    from ivy_lsp.infra.config import get_config

    cfg = get_config()
    apply_subsystem_levels()
    if cfg.debug_log:
        from ivy_lsp.infra.observability import init_tracer

        ws_root = cfg.workspace_root or os.getcwd()
        tracer = init_tracer(
            workspace_root=ws_root,
            log_path=cfg.debug_log_path,
        )
        if tracer is not None:
            log.info("Debug tracing enabled: %s", tracer.log_path)

    try:
        from ivy_lsp.infra.observability import (
            get_session_logger,
            install_session_jsonl_handler,
        )

        install_session_jsonl_handler()
        session_logger = get_session_logger()
        log_phase(
            log,
            category=LogCategory.MILESTONE,
            phase="startup",
            message="Observability paths ready",
            data={
                "events_file": (
                    None
                    if session_logger.events_file is None
                    else str(session_logger.events_file)
                ),
                "debug_log_enabled": cfg.debug_log,
                "debug_log_path": cfg.debug_log_path,
                "elapsed_ms": round((time.perf_counter() - startup_t0) * 1000, 2),
            },
            level=logging.INFO,
        )
    except Exception:
        log.debug("Session logger initialization skipped", exc_info=True)

    if cfg.trace_all_functions:
        summary = enable_package_instrumentation(
            "ivy_lsp",
            category=LogCategory.ACTIVITY,
            phase="deep-trace",
            channel="core",
        )
        log_phase(
            log,
            category=LogCategory.MILESTONE,
            phase="startup",
            message="Deep tracing enabled for ivy_lsp package",
            data={
                "trace_all_functions": True,
                "modules_scanned": summary.get("modules", 0),
                "wrapped_callables": summary.get("wrapped", 0),
            },
            level=logging.INFO,
        )

    # A profiled run's tool (ivy-lsp-performance ticket 13), started before the
    # watchdog, the sidecar and every worker, so it covers them; a value this
    # server cannot run stops it here (ticket 05, ruling R12).
    try:
        # The log's path names the profile; with no log, one in the temporary folder.
        profile_path = start_server_profile(
            cfg.profile,
            resolved_log_path
            or os.path.join(tempfile.gettempdir(), _launcher_style_log_name()),
        )
    except ProfileRefused as exc:
        log.critical("[PROFILE] %s The server does not start.", exc)
        sys.exit(1)
    if profile_path is not None:
        log_phase(
            log,
            category=LogCategory.MILESTONE,
            phase="startup",
            message=(
                f"Profiling with {os.environ[PROFILE_ENV]}; the profile goes to "
                f"{profile_path}"
            ),
            data={"profile": os.environ[PROFILE_ENV], "path": profile_path},
            level=logging.INFO,
        )

    # This process's footprint row every minute, and once at exit, in both
    # modes (ivy-lsp-performance 04, R3 and R14). Never stops the server.
    try:
        from ivy_lsp.infra.observability import get_session_logger

        start_footprint_sampler(get_session_logger())
    except Exception:
        log.warning("[FOOTPRINT] The footprint sampler did not start", exc_info=True)

    # Cleanup actions populated after discovery; the signal handler, the
    # parent watchdog and the clean end all exit through this list.
    _cleanup_actions: list[Callable[[], Any]] = []
    _exit_with_cleanup = functools.partial(_cleanup_and_exit, _cleanup_actions)

    # The exit codes of signals whose handler left the end to the watchdog below.
    # A SimpleQueue, whose put() a second signal may interrupt without a deadlock.
    _left_to_the_watchdog: queue.SimpleQueue[int] = queue.SimpleQueue()

    # One handler for SIGINT, SIGTERM and SIGHUP, registered before the mode split
    # so the delegator (--mcp) and the sidecar host both get it.
    _signal_handler = _make_signal_handler(
        _exit_with_cleanup, _left_to_the_watchdog.put
    )
    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)
    # The terminal closed. A server started under nohup keeps ignoring that, and
    # Windows has no such signal.
    if hasattr(signal, "SIGHUP") and signal.getsignal(signal.SIGHUP) == signal.SIG_DFL:
        signal.signal(signal.SIGHUP, _signal_handler)

    # Overwrite PID file with real Python PID (bash script wrote the uvx
    # wrapper PID which becomes stale when uvx exits after spawning us).
    _pid_file = _overwrite_pid_file()

    # Clean up the PID file on exit.
    if _pid_file:
        _cleanup_actions.append(functools.partial(_unlink_quietly, _pid_file))

        def _cleanup_pid(path: str = _pid_file) -> None:
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass
            except OSError as exc:
                logging.getLogger(__name__).debug("PID file cleanup failed: %s", exc)

        atexit.register(_cleanup_pid)

    # Parent-process watchdog: detect when Claude Code (our parent) dies.
    # On macOS/Linux, an orphaned process is reparented to PID 1 (launchd/init).
    # When this happens, the stdio pipes are broken and the server is useless.
    # It also ends the server for a signal handler that could not.
    _parent_pid = os.getppid()

    def _parent_watchdog():
        while True:
            try:
                left_exit_code = _left_to_the_watchdog.get(timeout=5)
            except queue.Empty:
                pass
            else:
                _exit_with_cleanup(left_exit_code)
            current_ppid = os.getppid()
            if current_ppid != _parent_pid:
                # Call _exit_with_cleanup directly instead of
                # os.kill(SIGTERM) — signal handlers run on the main thread,
                # so if it's blocked in a C extension without GIL release,
                # the signal is delayed indefinitely.
                try:
                    sys.stderr.write(
                        f"[ORPHAN] Parent PID changed {_parent_pid} -> "
                        f"{current_ppid} (parent died). Shutting down.\n"
                    )
                    sys.stderr.flush()
                except OSError:
                    pass
                _exit_with_cleanup(143)  # 128 + SIGTERM(15)

    _watchdog = threading.Thread(target=_parent_watchdog, daemon=True)
    _watchdog.start()

    if "--mcp" in sys.argv:
        # Standalone MCP server mode: stdio transport
        try:
            from ivy_lsp.core.workspace.detection import detect_ivy_workspace
            from ivy_lsp.mcp.startup import start_mcp

            workspace = None
            staging_dir = None

            for i, arg in enumerate(sys.argv):
                if arg == "--workspace" and i + 1 < len(sys.argv):
                    workspace = sys.argv[i + 1]
                elif arg == "--staging-dir" and i + 1 < len(sys.argv):
                    staging_dir = sys.argv[i + 1]

            # Auto-detect workspace scope
            ws_config = detect_ivy_workspace(
                start_dir=workspace or os.getcwd(),
                explicit_workspace=workspace,
            )
            log.info(
                "Workspace detection: root=%s, detected_by=%s, type=%s",
                ws_config.workspace_root,
                ws_config.detected_by,
                ws_config.project_type,
            )
            _MAX_MCP_RESTARTS = 3
            for _attempt in range(1, _MAX_MCP_RESTARTS + 1):
                # Reset stale sidecar state so each retry starts fresh
                set_sidecar_port(None)
                try:
                    start_mcp(
                        workspace_root=ws_config.workspace_root,
                        ws_config=ws_config,
                        staging_dir=staging_dir,
                    )
                    break  # Clean exit
                except BaseExceptionGroup as eg:
                    cancel_scope_errors = [
                        e
                        for e in eg.exceptions
                        if isinstance(e, (RuntimeError, BaseExceptionGroup))
                        and "cancel scope" in str(e).lower()
                    ]
                    if cancel_scope_errors and _attempt < _MAX_MCP_RESTARTS:
                        log.warning(
                            "[MCP-RESTART] Cancel scope crash (attempt %d/%d), "
                            "restarting... (upstream: github.com/"
                            "modelcontextprotocol/python-sdk/issues/577)",
                            _attempt,
                            _MAX_MCP_RESTARTS,
                        )
                        continue
                    log.critical(
                        "[MCP-FATAL] Ivy MCP server crashed: %s",
                        eg,
                        exc_info=True,
                    )
                    sys.exit(1)
                except RuntimeError as exc:
                    # Cancel-scope bug can also surface as a plain
                    # RuntimeError (not wrapped in ExceptionGroup).
                    if (
                        "cancel scope" in str(exc).lower()
                        and _attempt < _MAX_MCP_RESTARTS
                    ):
                        log.warning(
                            "[MCP-RESTART] Cancel scope RuntimeError (attempt %d/%d), "
                            "restarting... (upstream: github.com/"
                            "modelcontextprotocol/python-sdk/issues/577)",
                            _attempt,
                            _MAX_MCP_RESTARTS,
                        )
                        continue
                    # non-cancel-scope RuntimeError — let outer handler deal with it
                    raise
        except UnusableMcpError as e:
            # The package is installed, so its message, not "Missing dependency".
            log.critical("[MCP-FATAL] %s", e)
            sys.exit(1)
        except ImportError as e:
            log.critical(
                "[MCP-FATAL] Missing dependency: %s\n"
                "Install with: pip install ivy-lsp[mcp]",
                e,
            )
            sys.exit(1)
        except Exception as e:
            log.critical("[MCP-FATAL] Ivy MCP server crashed: %s", e, exc_info=True)
            sys.exit(1)
    else:
        # LSP server mode (default): stdio + optional MCP HTTP sidecar
        stop_full_collections(log)
        try:
            from lsprotocol import types as lsp

            from ivy_lsp.lsp.server import IvyLanguageServer

            server = IvyLanguageServer()
            _patch_pygls_converter(server)

            # pygls runs this before it stops on `exit`; it only records that
            # the notification came, for the last log line.
            exit_notified = threading.Event()

            @server.feature(lsp.EXIT)
            def _on_exit(*_args: Any) -> None:
                exit_notified.set()

            # Start MCP HTTP sidecar unless --lsp-only is passed
            if "--lsp-only" not in sys.argv:
                server.start_mcp_sidecar()
                # The sidecar host owns the files it wrote, the port file and
                # the session slot: remove each exact path on the signal path
                # and at exit, only while it still names this sidecar's port.
                for slot in (
                    server.mcp_sidecar_port_file,
                    server.mcp_sidecar_session_slot,
                ):
                    if slot is None:
                        continue
                    slot_path, sidecar_port = slot
                    _cleanup_actions.append(
                        functools.partial(_remove_port_file, slot_path, sidecar_port)
                    )
                    atexit.register(_remove_port_file, slot_path, sidecar_port)

            server.start_io()
            # pygls has returned (`exit`, or the end of stdin). Left to the
            # interpreter, the exit would tear down the whole heap, minutes on
            # a large workspace; os._exit skips that, after one cleanup here.
            end_cleanly(_cleanup_actions, exit_notified.is_set())
        except ImportError as e:
            log.critical(
                "Failed to start Ivy Language Server: missing dependency: %s",
                e,
            )
            sys.exit(1)
        except Exception as e:
            log.critical(
                "Ivy Language Server crashed: %s",
                e,
                exc_info=True,
            )
            sys.exit(1)


if __name__ == "__main__":
    main()
