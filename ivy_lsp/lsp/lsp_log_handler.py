"""LSP log handler — bridges Python logging to LSP window/logMessage."""

from __future__ import annotations

import logging
import sys
import threading
import time
from typing import TYPE_CHECKING

from lsprotocol import types as lsp

from ivy_lsp.infra.observability import ShownMessages

if TYPE_CHECKING:
    from ivy_lsp.lsp.server import IvyLanguageServer


class LspLogHandler(logging.Handler):
    """Bridge Python logging -> LSP window/logMessage notifications.

    Rate-limited to prevent flooding the stdio pipe, which can cause
    write-side blocking and contribute to thread pool starvation.

    A message already shown in the current period is hidden, and the message that
    ends the period says how often it was repeated. Only this handler hides
    repeats: the log file keeps every record.
    """

    _LEVEL_MAP = {
        logging.DEBUG: lsp.MessageType.Log,
        logging.INFO: lsp.MessageType.Info,
        logging.WARNING: lsp.MessageType.Warning,
        logging.ERROR: lsp.MessageType.Error,
        logging.CRITICAL: lsp.MessageType.Error,
    }

    _CAT_PRIORITY = {"MIL": 1, "DIA": 2, "PER": 3, "ACT": 4}
    _CAT_MIN_INTERVAL = {"MIL": 0.01, "DIA": 0.01, "PER": 0.1, "ACT": 0.1}
    _DEFAULT_MIN_INTERVAL = 0.05
    _MAX_MESSAGE_LEN = 8192  # 8 KB cap per log message

    _tls = threading.local()  # per-thread recursion guard

    def __init__(self, server: "IvyLanguageServer"):
        """Initialize with a reference to the language server."""
        super().__init__()
        self._server = server
        # No I/O under the lock, except for a record logged while this thread holds
        # it: garbage can be collected then, and a lost asyncio task logs an error.
        # Reentrant for that record.
        self._lock = threading.RLock()
        self._last_emit = 0.0
        self._drop_counts: dict = {}
        self._shown = ShownMessages()  # read and changed under _lock only
        self._pipe_dead = False

    @staticmethod
    def _extract_category(msg: str) -> str:
        if msg.startswith("[MIL"):
            return "MIL"
        if msg.startswith("[ACT"):
            return "ACT"
        if msg.startswith("[DIA"):
            return "DIA"
        if msg.startswith("[PER"):
            return "PER"
        return ""

    def emit(self, record: logging.LogRecord) -> None:
        """Emit a log record as a ``window/logMessage`` notification.

        A record that cannot be made into a message, such as one whose arguments
        do not fit its text, goes to ``handleError``, as in Python's own handlers.

        Args:
            record: The record to show.

        Raises:
            RecursionError: The stack was used up while the message was made;
                Python's own handlers let it through too.
        """
        try:
            self._show(record)
        except RecursionError:
            raise
        except Exception:
            self.handleError(record)

    def _show(self, record: logging.LogRecord) -> None:
        if self._pipe_dead:
            return
        # Per-thread recursion guard: pygls logs inside _send_data(),
        # which would re-enter this handler. Skip to prevent infinite loop.
        if getattr(self._tls, "sending", False):
            return

        # --- fast path: all state under lock (no I/O) ---
        with self._lock:
            now = time.monotonic()
            if record.levelno < logging.WARNING:
                msg = self.format(record)
                cat = self._extract_category(msg)
                min_interval = self._CAT_MIN_INTERVAL.get(
                    cat, self._DEFAULT_MIN_INTERVAL
                )
                if getattr(self._server, "initializing", False):
                    min_interval = max(min_interval, 1.0)
                if (now - self._last_emit) < min_interval:
                    cat_key = cat or "_untagged"
                    self._drop_counts[cat_key] = self._drop_counts.get(cat_key, 0) + 1
                    return
            else:
                msg = self.format(record)

            # A repeat returns here: it is not shown, so the time of the last
            # message and the drop counts stay as they are.
            repeats = self._shown.admit(record, now)
            if repeats is None:
                return

            if len(msg) > self._MAX_MESSAGE_LEN:
                msg = msg[: self._MAX_MESSAGE_LEN] + "... [truncated]"

            msg_type = self._LEVEL_MAP.get(record.levelno, lsp.MessageType.Log)
            notes = []
            if self._drop_counts:
                parts = []
                for k, v in sorted(self._drop_counts.items()):
                    label = k if k != "_untagged" else "other"
                    parts.append(f"{v} {label}")
                notes.append(", ".join(parts) + " messages suppressed")
                self._drop_counts = {}
            if repeats:
                notes.append(repeats)
            if notes:
                msg = f"{msg} [{'; '.join(notes)}]"
            self._last_emit = now

        # --- slow path: send notification WITHOUT holding lock ---
        self._tls.sending = True
        try:
            self._server.window_log_message(
                lsp.LogMessageParams(type=msg_type, message=msg)
            )
        except Exception as error:
            # A write that fails (OSError) is a lost client. It reaches this line
            # only where the writer is not guarded: the guard in pygls_patches
            # reports the loss itself and raises nothing. Without it, pygls passes
            # on only BrokenPipeError. Any other error concerns this message
            # alone, so later ones are still sent.
            later = ""
            if isinstance(error, OSError):
                self._pipe_dead = True
                later = ", and no later one will be"
            if sys.stderr:
                try:
                    sys.stderr.write(
                        "[ivy-lsp-fallback] a log message was not sent to the "
                        f"editor{later} ({error!r}): {msg!r}\n"
                    )
                except (OSError, ValueError):
                    pass  # stderr is gone too, so no place is left to say it
        finally:
            self._tls.sending = False
