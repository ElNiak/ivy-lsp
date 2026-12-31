"""Session-scoped observability logging for ivy-lsp.

Writes structured JSON events to per-session JSONL files using a path layout
compatible with panther-ivy-plugin hooks.

Two kinds of row reach ``events.jsonl``: the structured channels a caller
writes through :meth:`SessionEventLogger.log_event` (``mcp`` ``call_start`` /
``call_end``, ``analysis`` ``phase``), and the ``python-log`` mirror
:class:`SessionJsonLogHandler` makes of the root logger's records. The mirror
writes WARNING and above only (``IVY_OBSERVABILITY_LOG_LEVEL``, journal map
ticket 09, ruling 1): DEBUG and INFO records stay in ``ivy-lsp.log``, which
already holds them -- mirrored as JSON they were 79% of a measured stream and
drowned the 113 real warnings.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ivy_lsp.infra.utils.brought_links import brought_link_out
from ivy_lsp.infra.utils.private_files import make_private_folder, private_opener
from ivy_lsp.infra.utils.shared_folder import is_planted, read_own_text

# --- Session identity (journal map ticket 11, landed by 19 on 2026-09-22) ---
#
# One process, one bare id, pinned at startup. Until 2026-09-22 every root
# log record re-resolved the id through a 5 s file cache, so a session
# directory could change name mid-process; the engine hashed the session file
# on ``$IVY_WORKSPACE_ROOT or cwd``, a key the hook never wrote under; a dead
# ``resolve_session_id`` carried a third, different order; and an unresolved
# id was the literal string ``"unknown"`` -- a directory name shared by every
# process that could not say whose it was.

#: The source :func:`get_session_id_with_source` reports when nothing resolved.
UNRESOLVED = "unresolved"

#: The source name of step 5, Claude Code's record of this process's parent.
CLAUDE_SESSION_RECORD = "claude session record"

_pinned_session_id: str | None = None
_pinned_source: str = UNRESOLVED
_session_pinned = False
_warned_unresolved = False


def workspace_hash(workspace_root: str) -> str:
    """12-char SHA-256 hex hash matching the shell convention."""
    return hashlib.sha256(workspace_root.encode()).hexdigest()[:12]


#: The characters of a session id in the session file: it becomes a folder's name.
_FILED_SESSION_ID = re.compile(r"[A-Za-z0-9._-]+")


def _read_session_file(
    workspace_root: str,
    *,
    session_dir: str | None = None,
) -> str | None:
    """Read the bare session id the SessionStart hook filed for ``workspace_root``.

    ``<session_dir>/ivy-session-<hash>.id`` is the bootstrap hint the plugin's
    ``workspace/detect.py`` writes, keyed on the string its
    ``resolve_workspace_root()`` returns -- the same string the launcher
    exports as ``IVY_WORKSPACE_ROOT``. Read fresh on every call: the 5 s
    cache that used to sit here served a per-event re-resolution that
    ruling 3 retired.

    Any user can put a file of that name into ``/tmp``, so only this user's own
    file is read, and only a plain name in it is an id.

    Returns:
        The id, or ``None`` when the file is missing, empty, unreadable, a link
        or another user's, or holds the retired ``unknown`` sentinel or anything
        but letters, digits, ``.``, ``_`` and ``-``.
    """
    path = (
        Path(session_dir or _runtime_dir())
        / f"ivy-session-{workspace_hash(workspace_root)}.id"
    )
    try:
        value = read_own_text(path).strip()
    except OSError:
        return None
    if value in {".", "..", "unknown"} or not _FILED_SESSION_ID.fullmatch(value):
        return None
    return value


def _claude_config_dir() -> Path:
    """Claude Code's folder: ``$CLAUDE_CONFIG_DIR`` when set, else ``~/.claude``."""
    base = os.environ.get("CLAUDE_CONFIG_DIR", "").strip()
    return Path(base) if base else Path.home() / ".claude"


def claude_sessions_dir() -> Path:
    """Where Claude Code keeps one record per live process: ``<config dir>/sessions``.

    The config dir is ``$CLAUDE_CONFIG_DIR`` when set, else ``~/.claude``. Mirrors the
    plugin's ``lib.hook_utils.session.claude_sessions_dir`` (hooks never import the
    engine).
    """
    return _claude_config_dir() / "sessions"


#: The three answers of :func:`claude_process_state`.
CLAUDE_CONFIRMED = "confirmed"
CLAUDE_ABSENT = "absent"
CLAUDE_UNDETERMINED = "undetermined"


def _ps_start_utc(pid: int) -> tuple[str | None, str]:
    """Ask ``ps`` when ``pid`` started; "no such process" is not "no answer".

    ``ps`` runs in UTC and the C locale. It orders ``lstart`` by the locale it
    is handed, and Claude Code records ``procStart`` month first whatever the
    user's locale: under ``LANG=en_NZ.UTF-8`` ``ps`` prints
    ``Wed 21 Oct 14:46:43 2026`` where the record holds
    ``Wed Oct 21 14:46:43 2026``. ``LC_ALL=C`` gives the record's order,
    whichever of ``LC_ALL``, ``LC_TIME`` or ``LANG`` the process inherited.

    Returns:
        ``(start, "")`` with the whitespace-normalised UTC start time when
        ``ps`` printed one. Otherwise ``(None, why)``: :data:`CLAUDE_ABSENT`
        when ``ps`` ran and reported no such process, which it does by a
        non-zero exit with nothing on stderr; :data:`CLAUDE_UNDETERMINED` when
        ``ps`` could not run, passed its 2 s guard, failed and said why, or
        succeeded and printed nothing.
    """
    try:
        result = subprocess.run(
            ["ps", "-o", "lstart=", "-p", str(pid)],
            capture_output=True,
            text=True,
            timeout=2,
            env={**os.environ, "TZ": "UTC", "LC_ALL": "C"},
        )
    except (OSError, subprocess.SubprocessError):
        return None, CLAUDE_UNDETERMINED
    started = " ".join(result.stdout.split())
    if result.returncode == 0 and started:
        return started, ""
    if result.returncode != 0 and not result.stderr.strip():
        return None, CLAUDE_ABSENT
    return None, CLAUDE_UNDETERMINED


def process_start_utc(pid: int) -> str | None:
    """``ps -o lstart=`` of ``pid`` in UTC, spaces collapsed; None if it cannot say.

    The form Claude Code records as ``procStart`` (measured on 2.1.289, Statusline
    Repair 61).
    """
    return _ps_start_utc(pid)[0]


def read_claude_session_record(pid: int) -> str | None:
    """The session id that Claude Code's own record gives ``pid``.

    The record is ``<config dir>/sessions/<pid>.json``. Trusted only when it names
    ``pid``, carries an id, and its ``procStart`` is the live process's start time, so
    a record left for a reused PID names nobody. Mirrors the plugin's
    ``read_claude_session_record``; the plugin's parity test pins the two.

    Returns:
        The bare id, or ``None``.
    """
    try:
        data = json.loads((claude_sessions_dir() / f"{pid}.json").read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("pid") != pid:
        return None
    session_id = str(data.get("sessionId") or "").strip()
    recorded_start = " ".join(str(data.get("procStart") or "").split())
    if session_id in ("", "None", "null", "unknown") or not recorded_start:
        return None
    live_start = process_start_utc(pid)
    if live_start is None or " ".join(live_start.split()) != recorded_start:
        return None
    return session_id


def claude_process_state(pid: int) -> str:
    """Whether ``pid`` is a live Claude Code process: yes, no, or cannot tell.

    The same record and the same start-time test as
    :func:`read_claude_session_record`, with the one distinction that function
    does not make: it answers ``None`` both for a process that is gone and for
    a ``ps`` that gave no answer. A caller that removes a file on "no" must not
    remove it because ``ps`` was slow or could not run.

    Returns:
        :data:`CLAUDE_CONFIRMED` when the record names ``pid`` and its
        ``procStart`` is the live process's start. :data:`CLAUDE_ABSENT` on a
        definite no: there is no record, the record names another pid or
        carries no id or start, no such process exists, or its start time
        differs (the pid was reused). :data:`CLAUDE_UNDETERMINED` when the
        record could not be read for a reason other than its absence, or
        ``ps`` gave no answer.
    """
    try:
        text = (claude_sessions_dir() / f"{pid}.json").read_text()
    except FileNotFoundError:
        return CLAUDE_ABSENT
    except OSError:
        return CLAUDE_UNDETERMINED
    try:
        data = json.loads(text)
    except ValueError:
        return CLAUDE_ABSENT
    if not isinstance(data, dict) or data.get("pid") != pid:
        return CLAUDE_ABSENT
    session_id = str(data.get("sessionId") or "").strip()
    recorded_start = " ".join(str(data.get("procStart") or "").split())
    if session_id in ("", "None", "null", "unknown") or not recorded_start:
        return CLAUDE_ABSENT
    live_start, why_not = _ps_start_utc(pid)
    if live_start is None:
        return why_not
    return CLAUDE_CONFIRMED if live_start == recorded_start else CLAUDE_ABSENT


def _runtime_dir() -> str:
    """The configured ``runtime_dir``, where the session-id file lives.

    Read lazily, like :func:`_session_file_root`: the config loader logs, and a log
    record can reach this module.
    """
    from ivy_lsp.infra.config import get_config

    return get_config().runtime_dir


def _session_file_root() -> str | None:
    """The one string the session file is keyed on: the configured workspace root.

    ``ServerConfig.workspace_root`` is ``$IVY_WORKSPACE_ROOT``, what the
    launcher exports and what the hook hashed. Never the cwd: until
    2026-09-22 this fell back to ``os.getcwd()``, a second key the hook never
    wrote under.
    """
    from ivy_lsp.infra.config import get_config

    root = (get_config().workspace_root or "").strip()
    return root or None


def get_session_id_with_source(
    *, session_dir: str | None = None, claude_pid: int | None = None
) -> tuple[str | None, str]:
    """Resolve this process's session id and say which source supplied it.

    The order (journal map ticket 11, ruling 2; step 5 added by Statusline
    Repair 61). The plugin's
    ``lib.hook_utils.session.resolve_session_id_with_source`` carries the
    same seven lines, and the plugin's ``tests/test_session_id_order_parity.py``
    pins the two copies equal::

        1. the hook payload's session_id      (explicit; hooks only)
        2. IVY_SESSION_ID                       (passed down by the \
launcher that spawned this process)
        3. CLAUDE_SESSION_ID
        4. CLAUDE_CODE_SESSION_ID               (Claude Code's own \
variables, this process's environment)
        5. <Claude Code config dir>/sessions/<parent pid>.json   (Claude \
Code's own record of the process that spawned this one)
        6. /tmp/ivy-session-<hash of the resolved workspace root>.id   \
(bootstrap hint; last fallback)
        7. unresolved                           (never the string "unknown" as an id)

    The directory in step 6 is the configured ``runtime_dir`` (default
    ``/tmp``, so the path above is the default). Step 5 reads
    :func:`read_claude_session_record` for this process's parent.

    Line 1 has no engine form: a server is handed no hook payload, so it
    starts at line 2. Explicit before ambient, this process's environment
    before a shared file: the file says "the most recently started session
    in this workspace", the right answer only when nothing closer exists.
    Once :func:`pin_session_id` has run, the pinned value and its recorded
    source are returned and nothing is consulted again.

    Args:
        session_dir: Where the session file lives (the configured
            ``runtime_dir`` when omitted; tests redirect it).
        claude_pid: The Claude Code process whose record step 5 reads; this
            process's parent when omitted.

    Returns:
        ``(id, source)``: the bare id and the environment variable's name,
        :data:`CLAUDE_SESSION_RECORD` or ``"session file"``; or
        ``(None, "unresolved")``.
    """
    if _session_pinned:
        return _pinned_session_id, _pinned_source
    for var in ("IVY_SESSION_ID", "CLAUDE_SESSION_ID", "CLAUDE_CODE_SESSION_ID"):
        value = os.environ.get(var, "").strip()
        if value and value != "unknown":
            return value, var
    recorded = read_claude_session_record(
        os.getppid() if claude_pid is None else claude_pid
    )
    if recorded:
        return recorded, CLAUDE_SESSION_RECORD
    root = _session_file_root()
    if root:
        from_file = _read_session_file(root, session_dir=session_dir)
        if from_file:
            return from_file, "session file"
    return None, UNRESOLVED


def get_session_id(*, session_dir: str | None = None) -> str | None:
    """The bare session id this process serves, or ``None`` when unresolved.

    :func:`get_session_id_with_source` is the one implementation and carries
    the written order; this is the id alone.

    Args:
        session_dir: Where the session file lives (the configured
            ``runtime_dir`` when omitted; tests redirect it).

    Returns:
        The id, or ``None``. Never the string ``"unknown"``.
    """
    return get_session_id_with_source(session_dir=session_dir)[0]


def pin_session_id(session_id: str | None, *, source: str | None = None) -> str | None:
    """Fix this process's session id for its lifetime (ruling 3).

    ``__main__`` calls this once at startup with the resolved id; every later
    :func:`get_session_id` returns it without consulting the environment or
    the session file again, so a session directory cannot change name
    mid-process. Pinning ``None`` pins "unresolved": the process runs and
    writes no session events (:func:`get_session_logger`).

    Args:
        session_id: The bare id, or ``None``.
        source: What supplied it, for :func:`get_session_id_with_source` to
            keep reporting; ``"pinned"`` when not given for a real id.

    Returns:
        The pinned value.
    """
    global _pinned_session_id, _pinned_source, _session_pinned
    _pinned_session_id = session_id
    if session_id is None:
        _pinned_source = UNRESOLVED
    else:
        _pinned_source = source or "pinned"
    _session_pinned = True
    return session_id


def pinned_session_id() -> str | None:
    """The pinned id, or ``None`` when nothing is pinned or the pin is unresolved."""
    return _pinned_session_id if _session_pinned else None


def reset_session_pin() -> None:
    """Forget the pin (for tests); the next resolution consults the sources again."""
    global _pinned_session_id, _pinned_source, _session_pinned, _warned_unresolved
    _pinned_session_id = None
    _pinned_source = UNRESOLVED
    _session_pinned = False
    _warned_unresolved = False


def resolve_session_log_dir(
    session_id: str,
    *,
    observability_dir: str | None = None,
    workspace_root: str | None = None,
) -> Path:
    """Resolve per-session log directory with plugin-compatible priority.

    Priority:
      1. ``$IVY_OBSERVABILITY_DIR/sessions/<session_id>/``
      2. ``$IVY_WORKSPACE_ROOT/.observability/sessions/<session_id>/``
      3. ``<runtime_dir>/ivy-observability-<user id>/sessions/<session_id>/``

    The second place is passed over when a link that the repository holds leads
    it out of the workspace: its author chose where to. One that the user made
    is followed.

    The user's id is in the last name because the runtime directory can be
    shared, and one user cannot write in the folder another made there. That
    name can be foreseen, so the folder is made here, for the user alone, and
    looked at afterwards. Where it is a link or another user's, the third place
    is ``<Claude Code's folder>/panther-ivy-plugin/observability/`` instead,
    which nobody else can write to. The plugin's hooks take the same folder when
    they meet a planted name.

    One line on standard error says it when a place is passed over.
    """
    # Lazy import: config's loader logs, and a log record can reach this module.
    from ivy_lsp.infra.config import get_config

    explicit = (observability_dir or get_config().observability_dir or "").strip()
    if explicit:
        return Path(explicit) / "sessions" / session_id

    workspace = (workspace_root or os.environ.get("IVY_WORKSPACE_ROOT", "")).strip()
    if workspace:
        place = os.path.join(".observability", "sessions", session_id)
        found = brought_link_out(workspace, place)
        if found is None:
            return Path(workspace) / place
        link, what = found
        _tell_once(
            f"{link}, {what}, leads out of the workspace, so this session's records "
            "go elsewhere. IVY_OBSERVABILITY_DIR names a folder for them."
        )

    folder = Path(get_config().runtime_dir) / f"ivy-observability-{os.getuid()}"
    with contextlib.suppress(OSError):
        folder.mkdir(mode=0o700)
    if is_planted(folder):
        _tell_once(
            f"{folder} is a link or another user's, so this session's records go to "
            "Claude Code's folder. IVY_OBSERVABILITY_DIR names a folder for them."
        )
        folder = _claude_config_dir() / "panther-ivy-plugin" / "observability"
    return folder / "sessions" / session_id


@functools.lru_cache(maxsize=None)
def _tell_once(line: str) -> None:
    # Not logged: a log record can reach this module before it knows its folder.
    with contextlib.suppress(OSError, ValueError, AttributeError):
        sys.stderr.write(f"[ivy-lsp-logging] {line}\n")


# --- Error reporting helper ---

_error_count = 0
_last_error_report = 0.0
_ERROR_REPORT_INTERVAL = 60.0  # seconds


def _report_logging_error(exc: Exception, context: str) -> None:
    """Report a logging subsystem error without disrupting the caller.

    Rate-limited to at most one stderr message per 60 seconds.
    Always increments the error counter.
    """
    global _error_count, _last_error_report
    _error_count += 1
    now = time.monotonic()
    if (now - _last_error_report) >= _ERROR_REPORT_INTERVAL:
        _last_error_report = now
        try:
            sys.stderr.write(
                f"[ivy-lsp-logging] {context}: {type(exc).__name__}: {exc} "
                f"(total errors: {_error_count})\n"
            )
            sys.stderr.flush()
        except Exception:
            pass  # stderr itself is broken


def _maybe_rotate(
    filepath: Path,
    max_bytes: int = 5 * 1024 * 1024,  # 5 MB
    backup_count: int = 5,
) -> None:
    """Rotate filepath when it exceeds max_bytes (POSIX-atomic, lock-free).

    Safe with concurrent writers that use open/close per write (no cached
    file handles).  Worst-case race: one extra rotation cycle, zero data loss.
    """
    try:
        size = filepath.stat().st_size
    except OSError:
        return
    if size < max_bytes:
        return
    # Shift existing backups: .5 -> delete, .4 -> .5, ..., .1 -> .2
    for i in range(backup_count, 0, -1):
        src = filepath.parent / f"{filepath.name}.{i}"
        if i == backup_count:
            try:
                src.unlink()
            except OSError:
                pass
        else:
            dst = filepath.parent / f"{filepath.name}.{i + 1}"
            try:
                src.rename(dst)
            except OSError:
                pass
    # Rename current file to .1 — next append creates a fresh file
    try:
        filepath.rename(filepath.parent / f"{filepath.name}.1")
    except OSError:
        pass


@dataclass(frozen=True)
class _LoggerKey:
    session_id: str | None
    enabled: bool
    observability_dir: str | None
    workspace_root: str | None


class SessionEventLogger:
    """Append structured events to ``events.jsonl`` for one session.

    With no session id the logger is disabled and names no directory
    (journal map ticket 11, ruling 4): an unresolved process creates no
    ``sessions/unknown/``.
    """

    def __init__(  # noqa: D107
        self,
        *,
        session_id: str | None,
        enabled: bool,
        observability_dir: str | None,
        workspace_root: str | None,
    ) -> None:
        self._session_id = session_id
        self._enabled = enabled and session_id is not None
        self._log_dir: Path | None = None
        if session_id is not None:
            self._log_dir = resolve_session_log_dir(
                session_id,
                observability_dir=observability_dir,
                workspace_root=workspace_root,
            )
        self._drop_count: int = 0

    @property
    def session_id(self) -> str | None:
        """The session id this logger's rows carry, or ``None`` when unresolved."""
        return self._session_id

    @property
    def events_file(self) -> Path | None:
        """The JSONL events file, or ``None`` for an unresolved session."""
        if self._log_dir is None:
            return None
        return self._log_dir / "events.jsonl"

    def log_event(
        self,
        *,
        channel: str,
        event_type: str,
        name: str,
        status: str,
        payload: dict[str, Any] | None = None,
        duration_ms: float | None = None,
        call_id: str | None = None,
    ) -> Path | None:
        """Append one event to the session ``events.jsonl`` file.

        Never raises; returns ``None`` on failure or when disabled.
        """
        if not self._enabled or self._log_dir is None:
            return None

        events_file = self._log_dir / "events.jsonl"
        try:
            make_private_folder(self._log_dir)
            _maybe_rotate(events_file)
            event: dict[str, Any] = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "session_id": self._session_id,
                "channel": channel,
                "event_type": event_type,
                "name": name,
                "status": status,
                "cwd": os.environ.get("PWD", os.getcwd()),
                "pid": os.getpid(),
            }
            if duration_ms is not None:
                event["duration_ms"] = round(duration_ms, 2)
            if call_id:
                event["call_id"] = call_id
            if payload:
                event["payload"] = payload

            with open(
                events_file, "a", encoding="utf-8", opener=private_opener
            ) as handle:
                handle.write(json.dumps(event, default=str) + "\n")
            return events_file
        except (OSError, TypeError, ValueError) as exc:
            self._drop_count += 1
            _report_logging_error(exc, "session JSONL write")
            return None


# The logger and the key it was built for, replaced together in one step. No lock is
# held while a logger is built: Python can collect garbage then, and a lost asyncio
# task logs. That waits for a log handler, whose lock can be held by a thread that
# asks for the logger. Two threads can each build one; a logger holds no open file.
_keyed_logger: tuple[_LoggerKey, SessionEventLogger] | None = None
_handler_lock = threading.Lock()
_jsonl_handler: logging.Handler | None = None


class SessionJsonLogHandler(logging.Handler):
    """Logging handler that mirrors Python log records into session JSONL.

    Uses a thread-local re-entrance guard to prevent recursion when
    instrumented functions trigger log records during ``timed_phase``.
    """

    _guard = threading.local()

    def emit(self, record: logging.LogRecord) -> None:  # noqa: D102
        # Re-entrance guard: prevent recursion from instrumented call chains
        # (e.g., get_session_logger -> get_config -> timed_phase -> log -> emit)
        if getattr(self._guard, "emitting", False):
            return
        self._guard.emitting = True
        try:
            logger = get_session_logger()
            payload: dict[str, object] = {
                "logger": record.name,
                "level": record.levelname,
            }
            if hasattr(record, "module"):
                payload["module"] = record.module
            if hasattr(record, "funcName"):
                payload["function"] = record.funcName
            if hasattr(record, "lineno"):
                payload["line"] = record.lineno

            logger.log_event(
                channel="python-log",
                event_type="log",
                name=record.name,
                status=record.levelname.lower(),
                payload={
                    **payload,
                    "message": record.getMessage(),
                },
            )
        except Exception as exc:
            # Never propagate logging failures.
            _report_logging_error(exc, "session JSONL handler")
            return
        finally:
            self._guard.emitting = False


def _observability_log_level() -> int:
    """The level the python-log mirror writes at, from the config.

    ``IVY_OBSERVABILITY_LOG_LEVEL`` defaults to ``WARNING`` (journal map ticket
    09, ruling 1). An unknown name falls back to WARNING and is warned about
    once, here, before any handler is on the root logger.
    """
    from ivy_lsp.infra.config import get_config

    name = str(get_config().observability_log_level or "WARNING").upper()
    level = logging.getLevelName(name)
    if isinstance(level, int):
        return level
    logging.getLogger(__name__).warning(
        "IVY_OBSERVABILITY_LOG_LEVEL=%r is not a logging level; the python-log "
        "mirror writes WARNING and above",
        name,
    )
    return logging.WARNING


def install_session_jsonl_handler() -> None:
    """Install a singleton root logging handler for session JSONL mirroring.

    The handler's level is :func:`_observability_log_level`. The structured
    channels are written by :meth:`SessionEventLogger.log_event` directly and
    never pass through this handler, so the level cannot touch them.
    """
    global _jsonl_handler
    level = _observability_log_level()
    root = logging.getLogger()
    with _handler_lock:
        if _jsonl_handler is not None:
            return
        handler = SessionJsonLogHandler(level=level)
        root.addHandler(handler)
        _jsonl_handler = handler


def reset_session_jsonl_handler() -> None:
    """Remove the singleton mirror handler from the root logger (for tests)."""
    global _jsonl_handler
    root = logging.getLogger()
    with _handler_lock:
        if _jsonl_handler is not None:
            root.removeHandler(_jsonl_handler)
            _jsonl_handler = None


def get_session_logger(*, session_dir: str | None = None) -> SessionEventLogger:
    """Return a session logger keyed by current config/session state.

    The id is the pinned one once ``__main__`` has pinned it, else resolved
    in the written order. An unresolved id yields a **disabled** logger and
    one warning per process (journal map ticket 11, ruling 4): no
    ``sessions/unknown/`` directory, no events.
    """
    from ivy_lsp.infra.config import get_config

    cfg = get_config()
    session_id = get_session_id(session_dir=session_dir)
    key = _LoggerKey(
        session_id=session_id,
        enabled=cfg.observability_enabled and session_id is not None,
        observability_dir=cfg.observability_dir,
        workspace_root=cfg.workspace_root,
    )

    global _keyed_logger, _warned_unresolved
    keyed = _keyed_logger
    if keyed is not None and keyed[0] == key:
        return keyed[1]
    logger = SessionEventLogger(
        session_id=key.session_id,
        enabled=key.enabled,
        observability_dir=key.observability_dir,
        workspace_root=key.workspace_root,
    )
    _keyed_logger = (key, logger)

    # Once the logger is kept: the warning is itself a root log record, and the
    # mirror handler's emit re-enters here (finding the logger just built).
    if session_id is None and cfg.observability_enabled and not _warned_unresolved:
        _warned_unresolved = True
        logging.getLogger(__name__).warning(
            "session unresolved; observability disabled for this process "
            "(no IVY_SESSION_ID, CLAUDE_SESSION_ID or CLAUDE_CODE_SESSION_ID, "
            "no Claude Code record of the parent process, "
            "and no session file for workspace root %s)",
            _session_file_root() or "(none configured)",
        )
    return logger


def reset_session_logger() -> None:
    """Reset singleton logger state (intended for tests)."""
    global _keyed_logger, _warned_unresolved
    _keyed_logger = None
    _warned_unresolved = False
