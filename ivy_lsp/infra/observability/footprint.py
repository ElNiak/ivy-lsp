"""A process's own memory and CPU, as the session's rows record them.

ivy-lsp-performance 04, R3 and R14: a phase's end row carries the process's
peak resident memory, and every engine process writes a ``footprint`` row
every 60 s and one from its exit path. A footprint row carries current and
peak resident memory, CPU user and system seconds, and the summed current
memory and count of the process's living descendants (its pool workers, its
compile worker, and Ivy's subprocesses). Current memory and the descendants
come from psutil; without it the row says so, and the server runs on
(ivy-lsp-performance 14, plan-time ruling P3).
"""

from __future__ import annotations

import atexit
import logging
import resource
import sys
import threading
from typing import Any

logger = logging.getLogger(__name__)

#: How often a running engine process writes its footprint row, in seconds.
SAMPLE_INTERVAL_S = 60.0

_UNAVAILABLE = "psutil is not installed in the engine's environment"


def peak_rss_bytes() -> int:
    """Return this process's peak resident memory in bytes.

    ``getrusage`` reports ``ru_maxrss`` in bytes on macOS and in KiB on Linux.
    """
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


class FootprintSampler:
    """Writes this process's ``footprint`` row every interval, and once at exit.

    The logger and psutil are taken when the sampler is built, never on the
    exit path: that path runs in a signal handler too, where taking the
    session logger's lock or the import lock could deadlock, and where nothing
    may log. A row is one plain append, as every row is.

    Args:
        session_logger: The process's session event logger.
        interval_s: Seconds between two interval rows.
    """

    def __init__(
        self, session_logger: Any, interval_s: float = SAMPLE_INTERVAL_S
    ) -> None:
        """Take the logger and psutil now; warn once when psutil is missing."""
        self._session_logger = session_logger
        self._interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        try:
            import psutil
        except ImportError:
            self._psutil: Any = None
            self._process: Any = None
            logger.warning(
                "[FOOTPRINT] %s: footprint rows carry no current memory and no "
                "descendants",
                _UNAVAILABLE,
            )
        else:
            self._psutil = psutil
            self._process = psutil.Process()

    def start(self) -> "FootprintSampler":
        """Start the daemon thread that writes a row every interval."""
        self._thread = threading.Thread(
            target=self._run, name="ivy-footprint", daemon=True
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        """Stop the interval rows; the exit row can still be written."""
        self._stop.set()

    def _run(self) -> None:
        while not self._stop.wait(self._interval_s):
            self.write("interval")

    def write(self, trigger: str) -> None:
        """Append one ``footprint`` row named *trigger*; never raises."""
        try:
            self._session_logger.log_event(
                channel="process",
                event_type="footprint",
                name=trigger,
                status="ok",
                payload=self.sample(),
            )
        except Exception:
            # Observability must not affect the process, at exit least of all.
            pass

    def sample(self) -> dict[str, Any]:
        """Return this process's footprint now."""
        usage = resource.getrusage(resource.RUSAGE_SELF)
        sample: dict[str, Any] = {
            "peak_rss_bytes": peak_rss_bytes(),
            "cpu_user_s": round(usage.ru_utime, 3),
            "cpu_system_s": round(usage.ru_stime, 3),
        }
        if self._process is None:
            sample.update(
                rss_bytes=None,
                children_rss_bytes=None,
                children=None,
                unavailable=_UNAVAILABLE,
            )
            return sample
        sample["rss_bytes"] = self._process.memory_info().rss
        children_rss = 0
        children = 0
        for child in self._process.children(recursive=True):
            try:
                children_rss += child.memory_info().rss
            except self._psutil.Error:
                continue  # it ended, or is not ours to read
            children += 1
        sample["children_rss_bytes"] = children_rss
        sample["children"] = children
        return sample


_active: FootprintSampler | None = None


def start_footprint_sampler(
    session_logger: Any, interval_s: float = SAMPLE_INTERVAL_S
) -> FootprintSampler:
    """Start this process's sampler; :func:`write_exit_footprint` then uses it.

    The exit row is registered with ``atexit`` for a process that returns
    normally (the MCP process); a process that ends through ``os._exit``
    writes it on its own exit path, and ``atexit`` never runs.

    Args:
        session_logger: The process's session event logger.
        interval_s: Seconds between two interval rows.

    Returns:
        The running sampler.
    """
    global _active
    _active = FootprintSampler(session_logger, interval_s).start()
    atexit.register(write_exit_footprint)
    return _active


def write_exit_footprint() -> None:
    """Write the exit row through the running sampler, once, if one was started.

    Safe in a signal handler: no lock, no import, no logging.
    """
    global _active
    sampler = _active
    _active = None
    if sampler is not None:
        sampler.stop()
        sampler.write("exit")


def reset_footprint_sampler() -> None:
    """Stop and forget the running sampler, for tests."""
    global _active
    if _active is not None:
        _active.stop()
    _active = None
