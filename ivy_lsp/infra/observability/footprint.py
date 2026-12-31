"""A process's own memory and CPU, as the session's rows record them.

ivy-lsp-performance 04, R3 and R14: a phase's end row carries the process's
peak resident memory, and every engine process writes a ``footprint`` row
every 60 s and one from its exit path. A footprint row carries current and
peak resident memory, CPU user and system seconds, and the summed current
memory and count of the process's living descendants (its pool workers, its
compile worker, and Ivy's subprocesses). Current memory and the descendants
come from psutil; without it the row says so, and the server runs on
(ivy-lsp-performance 14, plan-time ruling P3).

On macOS a row also carries the physical footprint that libproc reports:
resident memory plus the pages the memory compressor holds, which a resident
size leaves out. It records the process's own footprint, the kernel's
lifetime peak of it, and the summed footprint of the living descendants.
Where libproc cannot be loaded or cannot read the process (on Linux, for
one), those three fields are None and ``phys_footprint_unavailable`` says
why.
"""

from __future__ import annotations

import atexit
import ctypes
import logging
import os
import resource
import sys
import threading
from typing import Any

logger = logging.getLogger(__name__)

#: How often a running engine process writes its footprint row, in seconds.
SAMPLE_INTERVAL_S = 60.0

_UNAVAILABLE = "psutil is not installed in the engine's environment"

#: macOS's libproc, whose ``proc_pid_rusage`` reads a process's physical
#: footprint: its resident pages plus the pages the memory compressor holds,
#: which a resident size leaves out.
_LIBPROC_PATH = "/usr/lib/libproc.dylib"
_RUSAGE_INFO_V4 = 4
_UNREADABLE = "libproc's proc_pid_rusage could not read this process"


class _RusageInfoV4(ctypes.Structure):
    """``struct rusage_info_v4`` as macOS's ``sys/resource.h`` declares it.

    The kernel writes the whole structure, so every field is declared.
    """

    _fields_ = [("ri_uuid", ctypes.c_uint8 * 16)] + [
        (name, ctypes.c_uint64)
        for name in (
            "ri_user_time",
            "ri_system_time",
            "ri_pkg_idle_wkups",
            "ri_interrupt_wkups",
            "ri_pageins",
            "ri_wired_size",
            "ri_resident_size",
            "ri_phys_footprint",
            "ri_proc_start_abstime",
            "ri_proc_exit_abstime",
            "ri_child_user_time",
            "ri_child_system_time",
            "ri_child_pkg_idle_wkups",
            "ri_child_interrupt_wkups",
            "ri_child_pageins",
            "ri_child_elapsed_abstime",
            "ri_diskio_bytesread",
            "ri_diskio_byteswritten",
            "ri_cpu_time_qos_default",
            "ri_cpu_time_qos_maintenance",
            "ri_cpu_time_qos_background",
            "ri_cpu_time_qos_utility",
            "ri_cpu_time_qos_legacy",
            "ri_cpu_time_qos_user_initiated",
            "ri_cpu_time_qos_user_interactive",
            "ri_billed_system_time",
            "ri_serviced_system_time",
            "ri_logical_writes",
            "ri_lifetime_max_phys_footprint",
            "ri_instructions",
            "ri_cycles",
            "ri_billed_energy",
            "ri_serviced_energy",
            "ri_interval_max_phys_footprint",
            "ri_runnable_time",
        )
    ]


def _open_proc_pid_rusage() -> tuple[Any, str | None]:
    """Return libproc's ``proc_pid_rusage``, or None and why it is unavailable."""
    if sys.platform != "darwin":
        return None, f"libproc's proc_pid_rusage does not exist on {sys.platform}"
    try:
        return ctypes.CDLL(_LIBPROC_PATH).proc_pid_rusage, None
    except (OSError, AttributeError) as exc:
        return None, f"libproc's proc_pid_rusage could not be loaded: {exc}"


def _read_physical_footprint(proc_pid_rusage: Any, pid: int) -> tuple[int, int] | None:
    """Return *pid*'s physical footprint and its lifetime peak in bytes, or None.

    Each read fills its own structure: the interval thread and the exit path
    can read at the same moment.
    """
    info = _RusageInfoV4()
    if proc_pid_rusage(pid, _RUSAGE_INFO_V4, ctypes.byref(info)) != 0:
        return None
    return int(info.ri_phys_footprint), int(info.ri_lifetime_max_phys_footprint)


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
        self._proc_pid_rusage, self._footprint_unavailable = _open_proc_pid_rusage()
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
        reader = self._proc_pid_rusage
        unavailable = self._footprint_unavailable
        own = None if reader is None else _read_physical_footprint(reader, os.getpid())
        if reader is not None and own is None:
            reader, unavailable = None, _UNREADABLE
        sample["phys_footprint_bytes"] = None if own is None else own[0]
        sample["peak_phys_footprint_bytes"] = None if own is None else own[1]
        if unavailable is not None:
            sample["phys_footprint_unavailable"] = unavailable
        if self._process is None:
            sample.update(
                rss_bytes=None,
                children_rss_bytes=None,
                children_phys_footprint_bytes=None,
                children=None,
                unavailable=_UNAVAILABLE,
            )
            return sample
        sample["rss_bytes"] = self._process.memory_info().rss
        children_rss = 0
        children_footprint = None if reader is None else 0
        children = 0
        for child in self._process.children(recursive=True):
            try:
                children_rss += child.memory_info().rss
            except self._psutil.Error:
                continue  # it ended, or is not ours to read
            children += 1
            if children_footprint is not None:
                reading = _read_physical_footprint(reader, child.pid)
                if reading is not None:  # None: it ended since
                    children_footprint += reading[0]
        sample["children_rss_bytes"] = children_rss
        sample["children_phys_footprint_bytes"] = children_footprint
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
