"""Entry point for running the Ivy Language Server.

Supports three modes:
  - Default:     LSP over stdio + MCP HTTP sidecar (unified process)
  - --mcp:       Standalone MCP server over stdio
  - --lsp-only:  LSP over stdio without MCP sidecar
"""

import atexit
import hashlib
import logging
import os
import signal
import sys
import tempfile
import threading
import time
from typing import Any

if sys.version_info >= (3, 11):
    _BaseExceptionGroup = BaseExceptionGroup
else:
    from exceptiongroup import BaseExceptionGroup as _BaseExceptionGroup

from ivy_lsp.infra.observability import (
    LogCategory,
    call_context,
    enable_package_instrumentation,
    log_phase,
)
from ivy_lsp.mcp.client import set_sidecar_client, set_sidecar_port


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


def _parse_mcp_port() -> int:
    """Parse MCP port from --mcp-port arg or IVY_MCP_PORT env var."""
    for i, arg in enumerate(sys.argv):
        if arg == "--mcp-port" and i + 1 < len(sys.argv):
            try:
                return int(sys.argv[i + 1])
            except ValueError:
                pass
    env_port = os.environ.get("IVY_MCP_PORT", "")
    if env_port:
        try:
            return int(env_port)
        except ValueError:
            pass
    return 0  # use default (19847)


def _setup_log_rotation() -> str:
    """Add a rotating file handler for MCP/LSP server logs.

    Writes to the session log directory when available, falling back to
    ``/tmp/ivy-lsp.log``.  Returns the resolved log path.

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
    from logging.handlers import RotatingFileHandler

    log_path = os.environ.get("IVY_LSP_LOG_FILE", "")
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
            else:
                session_dir = resolve_session_log_dir(session_id)
                session_dir.mkdir(parents=True, exist_ok=True)
                log_path = str(session_dir / _launcher_style_log_name())
        except Exception:
            log_path = "/tmp/ivy-lsp.log"
    try:
        max_bytes = int(os.environ.get("IVY_LSP_LOG_MAX_BYTES", str(10 * 1024 * 1024)))
    except (ValueError, TypeError):
        max_bytes = 10 * 1024 * 1024
    try:
        backup_count = int(os.environ.get("IVY_LSP_LOG_BACKUP_COUNT", "3"))
    except (ValueError, TypeError):
        backup_count = 3
    handler = RotatingFileHandler(
        log_path,
        maxBytes=max_bytes,
        backupCount=backup_count,
        encoding="utf-8",
    )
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


def _find_session_heartbeat() -> str | None:
    """Locate this session's heartbeat file, if one was registered.

    The bash launcher writes heartbeat files at
    ``/tmp/ivy-lsp-sessions/{ws_hash}/{session_tag}.heartbeat``.
    We reconstruct the path from the same environment variables.
    """
    ws_root = os.environ.get("IVY_WORKSPACE_ROOT", "")
    session_tag = os.environ.get("IVY_SESSION_ID", "")
    if not ws_root or not session_tag:
        return None
    ws_hash = hashlib.sha256(ws_root.encode()).hexdigest()[:12]
    path = f"/tmp/ivy-lsp-sessions/{ws_hash}/{session_tag}.heartbeat"
    return path if os.path.exists(path) else None


def _overwrite_pid_file() -> str | None:
    """Overwrite the PID file with the current Python process PID.

    The bash launcher (start-ivy-server.sh) writes the uvx wrapper PID.
    After exec, uvx spawns the Python ivy_lsp process as a child, so the
    tracked PID goes stale when uvx exits. This overwrites with the real PID.

    Returns the PID file path (for reuse by the caller), or None.
    """
    pid_path = os.environ.get("IVY_PID_FILE")
    if not pid_path:
        return None
    try:
        with open(pid_path, "w") as f:
            f.write(str(os.getpid()))
    except OSError as exc:
        logging.getLogger(__name__).debug("PID file overwrite failed: %s", exc)
    return pid_path


def main():
    """Start the Ivy Language Server in LSP, MCP, or unified mode."""
    startup_t0 = time.perf_counter()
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
    # don't need log rotation, debug tracing, or SIGTERM handling.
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
    # process's stderr is redirected to the same log destination.
    for _h in logging.getLogger().handlers:
        if (
            isinstance(_h, logging.StreamHandler)
            and not isinstance(_h, logging.FileHandler)
            and getattr(_h, "stream", None) is sys.stderr
        ):
            _h.setLevel(logging.WARNING)
            break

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

    # Add dedup filter to suppress cascading duplicate messages
    from ivy_lsp.infra.observability import DedupFilter

    logging.getLogger().addFilter(DedupFilter())

    # Initialize debug tracer if enabled
    from ivy_lsp.infra.config import get_config

    cfg = get_config()
    if cfg.debug_log:
        from ivy_lsp.infra.observability import init_tracer

        ws_root = cfg.workspace or cfg.workspace_root or os.getcwd()
        tracer = init_tracer(
            workspace_root=ws_root,
            log_path=cfg.debug_log_path,
        )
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

    # Paths populated after discovery; the SIGTERM handler closes over this list.
    _sigterm_cleanup_paths: list[str] = []

    def _sigterm_cleanup_and_exit(exit_code: int) -> None:
        """Clean up PID/heartbeat files and terminate immediately.

        Uses os._exit() to avoid the threading deadlock that occurs when
        SystemExit is raised during interpreter finalization. Avoids
        logging.shutdown() which can itself deadlock if a daemon thread
        holds a logging lock when the signal arrives.
        """
        from ivy_lsp.infra.utils.async_subprocess import kill_all_registered

        kill_all_registered()
        for path in _sigterm_cleanup_paths:
            try:
                os.unlink(path)
            except OSError:
                pass
        os._exit(exit_code)

    def _sigterm_handler(signum, frame):
        # Write directly to stderr — logging calls can deadlock here.
        try:
            sys.stderr.write(
                f"[SIGTERM] Server received signal {signum} "
                f"(PID={os.getpid()}). Shutting down.\n"
            )
            sys.stderr.flush()
        except OSError:
            pass
        _sigterm_cleanup_and_exit(128 + signum)

    signal.signal(signal.SIGTERM, _sigterm_handler)

    # Overwrite PID file with real Python PID (bash script wrote the uvx
    # wrapper PID which becomes stale when uvx exits after spawning us).
    _pid_file = _overwrite_pid_file()

    # Clean up PID file and session heartbeat on exit.
    if _pid_file:
        _sigterm_cleanup_paths.append(_pid_file)

        def _cleanup_pid(path: str = _pid_file) -> None:
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass
            except OSError as exc:
                logging.getLogger(__name__).debug("PID file cleanup failed: %s", exc)

        atexit.register(_cleanup_pid)

    # Remove session heartbeat file so other tooling knows this session
    # is no longer active.  The heartbeat is written by start-ivy-server.sh
    # at /tmp/ivy-lsp-sessions/{ws_hash}/{session_tag}.heartbeat.
    _heartbeat = _find_session_heartbeat()
    if _heartbeat:
        _sigterm_cleanup_paths.append(_heartbeat)

        def _cleanup_heartbeat(path: str = _heartbeat) -> None:
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass
            except OSError as exc:
                logging.getLogger(__name__).debug("Heartbeat cleanup failed: %s", exc)

        atexit.register(_cleanup_heartbeat)

    # Parent-process watchdog: detect when Claude Code (our parent) dies.
    # On macOS/Linux, an orphaned process is reparented to PID 1 (launchd/init).
    # When this happens, the stdio pipes are broken and the server is useless.
    _parent_pid = os.getppid()

    def _parent_watchdog():
        import time

        while True:
            time.sleep(5)
            current_ppid = os.getppid()
            if current_ppid != _parent_pid:
                # Call _sigterm_cleanup_and_exit directly instead of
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
                _sigterm_cleanup_and_exit(143)  # 128 + SIGTERM(15)

    _watchdog = threading.Thread(target=_parent_watchdog, daemon=True)
    _watchdog.start()

    if "--mcp" in sys.argv:
        # Standalone MCP server mode: stdio transport
        try:
            from ivy_lsp.core.workspace.detection import detect_ivy_workspace
            from ivy_lsp.mcp.startup import start_mcp

            workspace = None
            docker_image = os.environ.get("IVY_DOCKER_IMAGE")
            base_path = os.environ.get("IVY_BASE_PATH")
            staging_dir = None

            for i, arg in enumerate(sys.argv):
                if arg == "--workspace" and i + 1 < len(sys.argv):
                    workspace = sys.argv[i + 1]
                elif arg == "--docker-image" and i + 1 < len(sys.argv):
                    docker_image = sys.argv[i + 1]
                elif arg == "--base-path" and i + 1 < len(sys.argv):
                    base_path = sys.argv[i + 1]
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
                set_sidecar_client(None)
                set_sidecar_port(None)
                try:
                    start_mcp(
                        workspace_root=ws_config.workspace_root,
                        ws_config=ws_config,
                        docker_image=docker_image,
                        base_path=base_path,
                        staging_dir=staging_dir,
                    )
                    break  # Clean exit
                except _BaseExceptionGroup as eg:
                    cancel_scope_errors = [
                        e
                        for e in eg.exceptions
                        if isinstance(e, (RuntimeError, _BaseExceptionGroup))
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
                    raise  # non-cancel-scope RuntimeError — let outer handler deal with it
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
        try:
            from ivy_lsp.lsp.server import IvyLanguageServer

            server = IvyLanguageServer()
            _patch_pygls_converter(server)

            # Start MCP HTTP sidecar unless --lsp-only is passed
            if "--lsp-only" not in sys.argv:
                mcp_port = _parse_mcp_port()
                server.start_mcp_sidecar(port=mcp_port)

            server.start_io()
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
