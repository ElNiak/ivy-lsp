"""The profile switch: a profiled run's tool, in a server and its spawn children.

``IVY_LSP_PROFILE`` names one tool (ivy-lsp-performance ticket 05, rulings R1,
R2 and R7; ticket 13's plan-time ruling P1):

- ``yappi``: yappi on the wall clock, over every thread;
- ``yappi-cpu``: yappi on the cpu clock;
- ``memray``: memray's heap capture;
- ``memray-native``: the same with native traces.

Unset or empty is off. The variable is read only from the environment (P2), as
every spawn child reads it.

- **A server** (the MCP process and the Language Server, R4) starts the tool
  once its log is set up, with :func:`start_server_profile`, and refuses to
  start when the value is unknown or the tool cannot run (R12). It hands the
  value and its log's stem down in the environment.
- **A spawn child** (an index pool worker, a compile worker) that finds both
  starts the same tool with :func:`start_child_profile`, and never refuses.

A profile is written beside its process's log, or in the temporary folder when the
server has none, and named after it (R9): ``<stem>.yappi-wall.pstat``,
``<stem>.yappi-cpu.pstat`` or ``<stem>.memray.bin``, where the stem is the log's
path without ``.log``; a child writes ``<stem>.child-<pid>.<suffix>``. A profile is
its owner's alone to read, as a log is.

:func:`save_active` writes the profile once: a server calls it just before
``os._exit`` and through ``atexit`` at a normal end; a child through ``atexit``,
before its parent watch's ``os._exit``, and when a compile returns. A yappi
child also saves every :data:`CHILD_SAVE_INTERVAL_S` seconds (P3), because the
server SIGKILLs its children at exit. memray writes its capture as the process
runs, and ticket 02 found it readable after ``SIGKILL``, so it needs no
interval.

yappi and memray are imported only when a run asks for them: neither is
installed in the engine's own environment (R8).
"""

from __future__ import annotations

import atexit
import contextlib
import importlib
import logging
import os
import tempfile
import threading
from dataclasses import dataclass
from typing import Any, Protocol

from ivy_lsp.infra.utils.private_files import close_to_owner

logger = logging.getLogger(__name__)

#: The variable that names a profiled run's tool.
PROFILE_ENV = "IVY_LSP_PROFILE"
#: The variable a profiled server hands its log's stem down in.
STEM_ENV = "IVY_LSP_PROFILE_STEM"
#: How often a yappi-profiled spawn child saves (ticket 13, ruling P3): the
#: server SIGKILLs its children at exit, so a kill loses at most this much.
CHILD_SAVE_INTERVAL_S = 30.0
#: The name of a child's saving thread.
SAVER_THREAD_NAME = "ivy-profile-saver"


@dataclass(frozen=True)
class _Tool:
    """What one ``IVY_LSP_PROFILE`` value starts."""

    module: str  # the package imported to run it
    suffix: str  # appended to the log's stem
    clock: str | None = None  # yappi's clock; None for memray
    native: bool = False  # memray's native traces


#: Every value the switch knows, in the order a refusal names them.
TOOLS: dict[str, _Tool] = {
    "yappi": _Tool("yappi", ".yappi-wall.pstat", clock="wall"),
    "yappi-cpu": _Tool("yappi", ".yappi-cpu.pstat", clock="cpu"),
    "memray": _Tool("memray", ".memray.bin"),
    "memray-native": _Tool("memray", ".memray.bin", native=True),
}


class ProfileRefused(Exception):
    """``IVY_LSP_PROFILE`` names a tool this server cannot run.

    The server then refuses to start (ivy-lsp-performance ticket 05, ruling
    R12, the user's): a variable left set in a real session stops its server.
    """


class _Profile(Protocol):
    path: str
    #: Whether the profile is written only when saved, so a child saves it on
    #: an interval; memray writes its capture while it runs.
    saved_on_demand: bool

    def start(self) -> None: ...

    def write(self) -> None: ...

    def finish(self) -> None: ...


def _answer_self(logger: Any, _name: str) -> Any:
    return logger


def _quiet_plys_null_loggers() -> None:
    """Make ply's two NullLogger classes answer only the names they lack.

    ``ply.lex`` and ``ply.yacc`` each define a NullLogger whose ``__getattribute__``
    answers every name with the logger itself, ``__class__`` included. yappi reads a
    profiled method's class through that lookup, takes the logger for a type, and the
    process dies by SIGSEGV; the Ivy lexer builds one at import, so every
    yappi-profiled engine process died there (ivy-lsp-performance ticket 13's
    evidence, ruling P5). With ``__getattr__`` in its place a logger swallows every
    call as before and its class is a type. The classes are patched in place, so a
    logger built earlier is cured too; only a yappi run calls this.
    """
    for name in ("ply.lex", "ply.yacc"):
        try:
            logger_class = importlib.import_module(name).NullLogger
        except (ImportError, AttributeError):
            continue
        if "__getattribute__" in logger_class.__dict__:
            delattr(logger_class, "__getattribute__")
            setattr(logger_class, "__getattr__", _answer_self)


class _YappiProfile:
    """yappi over every thread, current and future, saved in pstat format."""

    saved_on_demand = True

    def __init__(self, yappi: Any, clock: str, path: str) -> None:
        self._yappi = yappi
        self._clock = clock
        self.path = path

    def start(self) -> None:
        _quiet_plys_null_loggers()
        self._yappi.set_clock_type(self._clock)
        self._yappi.start(builtins=False, profile_threads=True)

    def write(self) -> None:
        """Save the stats so far; yappi keeps running."""
        _save_stats_atomically(self._yappi, self.path)

    def finish(self) -> None:
        self._yappi.stop()
        self.write()


class _MemrayProfile:
    """memray's capture, written while it runs; the save leaves the tracker.

    The tracker is entered from a call, never at import: ticket 02 found a
    start from ``sitecustomize`` recorded empty stacks.
    """

    saved_on_demand = False

    def __init__(self, memray: Any, native: bool, path: str) -> None:
        self._tracker = memray.Tracker(path, native_traces=native)
        self.path = path

    def start(self) -> None:
        self._tracker.__enter__()
        close_to_owner(self.path)

    def write(self) -> None:
        """Nothing to do: the capture file is written as the process runs."""

    def finish(self) -> None:
        self._tracker.__exit__(None, None, None)


def _build(tool: _Tool, module: Any, path: str) -> _Profile:
    """The profile *tool* runs with its imported *module*, written to *path*."""
    if tool.clock is not None:
        return _YappiProfile(module, tool.clock, path)
    return _MemrayProfile(module, tool.native, path)


def _save_stats_atomically(yappi: Any, path: str) -> None:
    """Write yappi's stats to *path* through a temporary file in its folder.

    ``os.replace`` makes the new file appear whole, so a process killed in the
    middle of a save keeps the profile it saved before. The folder can be one that
    every user writes to, so the temporary file is new and has a name nobody can
    foresee; it is made with mode 0600.
    """
    folder, name = os.path.split(os.path.abspath(path))
    descriptor, temporary = tempfile.mkstemp(dir=folder, prefix=f"{name}.tmp-")
    os.close(descriptor)
    try:
        yappi.get_func_stats().save(temporary, type="pstat")
        os.replace(temporary, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temporary)
        raise


class _ActiveProfile:
    """The running profile: finished once, and in a child saved on an interval.

    One lock serialises the interval saves and the final save, which may run on
    another thread (a pool worker's parent watch); the final save stops the
    saver first, so no interval save follows it.
    """

    def __init__(self, tool: _Profile) -> None:
        self._tool = tool
        self.path = tool.path
        self._finished = False
        # Reentrant: a signal can land while this thread saves, and its handler asks
        # for the save too. That second save does nothing, and the process then ends;
        # its profile can be missing or cut short. With a plain lock it would never end.
        self._save_lock = threading.RLock()
        self._stop = threading.Event()

    def save_every(self, interval_s: float) -> None:
        """Start the daemon thread that saves the profile every *interval_s* seconds."""
        threading.Thread(
            target=self._save_until_stopped,
            args=(interval_s,),
            name=SAVER_THREAD_NAME,
            daemon=True,
        ).start()

    def _save_until_stopped(self, interval_s: float) -> None:
        while not self._stop.wait(interval_s):
            with self._save_lock:
                if self._finished:
                    return
                try:
                    self._tool.write()
                except Exception as exc:
                    logger.warning(
                        "The profile %s was not saved on its interval: %s: %s",
                        self.path,
                        type(exc).__name__,
                        exc,
                    )

    def stop_saving(self) -> None:
        """Stop the interval saves without a final one."""
        self._stop.set()

    def finish(self) -> None:
        with self._save_lock:
            if self._finished:
                return
            self._finished = True
            self._stop.set()
            self._tool.finish()


_active: _ActiveProfile | None = None


def _stem(log_path: str) -> str:
    """*log_path* without its ``.log`` suffix."""
    return log_path[: -len(".log")] if log_path.endswith(".log") else log_path


def start_server_profile(value: str | None, log_path: str) -> str | None:
    """Start the tool *value* names in this server.

    Args:
        value: ``IVY_LSP_PROFILE``'s value; None or blank is off.
        log_path: The path of this process's log, which names the profile. A
            server with no log gives the path its log would have had in the
            temporary folder.

    Returns:
        The path the profile is written to, or None when profiling is off.

    Raises:
        ProfileRefused: *value* is not one of :data:`TOOLS`, or its tool cannot
            be imported, or it raised when started.
    """
    global _active
    name = (value or "").strip().lower()
    if not name:
        return None
    tool = TOOLS.get(name)
    if tool is None:
        raise ProfileRefused(
            f"{PROFILE_ENV}={value!r} is not a profile this server knows "
            f"({', '.join(TOOLS)}). Unset it, or set one of those."
        )
    try:
        module = importlib.import_module(tool.module)
    except ImportError as exc:
        raise ProfileRefused(
            f"{PROFILE_ENV}={value!r} names {tool.module}, which this server "
            f"cannot import ({type(exc).__name__}: {exc}). Install the engine's "
            f"profile extra into a folder on PYTHONPATH, or unset {PROFILE_ENV}."
        ) from exc
    try:
        running = _build(tool, module, _stem(log_path) + tool.suffix)
        running.start()
    except Exception as exc:
        raise ProfileRefused(
            f"{PROFILE_ENV}={value!r}: {tool.module} could not start "
            f"({type(exc).__name__}: {exc}). Unset {PROFILE_ENV}, or remove the "
            "cause."
        ) from exc
    _active = _ActiveProfile(running)
    # Spawn children copy this environment when they start: the value as read
    # and the stem, which the launcher's IVY_LSP_LOG_FILE does not carry when
    # the engine named its own log.
    stem = _stem(log_path)
    os.environ[PROFILE_ENV] = name
    os.environ[STEM_ENV] = stem
    # A normal return and a sys.exit run no _cleanup_and_exit; this saves them.
    atexit.register(save_active)
    return running.path


def start_child_profile(interval_s: float = CHILD_SAVE_INTERVAL_S) -> str | None:
    """Start, in a spawn child, the tool its profiled server handed down.

    A child profiles only when both ``IVY_LSP_PROFILE`` and
    ``IVY_LSP_PROFILE_STEM`` are set, so only a profiled server's children do:
    not the ``index`` subcommand's, not ``multiprocessing``'s resource tracker,
    and never an Ivy subprocess, which runs no ivy-lsp code. It never refuses
    and never raises: the server refused already when it could not start the
    tool, and a pool initializer that raises breaks the pool. A yappi child
    also saves every *interval_s* seconds, because the server SIGKILLs it.

    Args:
        interval_s: Seconds between a yappi child's saves.

    Returns:
        The path the child's profile is written to, or None when it runs
        unprofiled.
    """
    global _active
    name = os.environ.get(PROFILE_ENV, "").strip().lower()
    stem = os.environ.get(STEM_ENV, "")
    if not name or not stem:
        return None
    try:
        tool = TOOLS[name]
        module = importlib.import_module(tool.module)
        running = _build(tool, module, f"{stem}.child-{os.getpid()}{tool.suffix}")
        running.start()
    except Exception as exc:
        logger.warning(
            "Spawn child %d could not start the %s profile; it runs unprofiled: "
            "%s: %s",
            os.getpid(),
            name,
            type(exc).__name__,
            exc,
        )
        return None
    _active = _ActiveProfile(running)
    if running.saved_on_demand:
        _active.save_every(interval_s)
    atexit.register(save_active)
    return running.path


def save_active() -> None:
    """Write the profile this process runs, once; a later call does nothing.

    Never raises and never logs: the signal path and the clean end call it
    after the log handlers are closed, just before ``os._exit``. A failed save
    is named in one line written straight to fd 2, as the signal handler
    writes its own.
    """
    active = _active
    if active is None:
        return
    try:
        active.finish()
    except Exception as exc:
        line = f"[PROFILE] The profile {active.path} was not saved: "
        line += f"{type(exc).__name__}: {exc}\n"
        try:
            os.write(2, line.encode())
        except OSError:
            pass  # fd 2 is gone too; nothing is left to tell


def reset_active() -> None:
    """Drop the running profile unsaved, and stop its saver (tests only)."""
    global _active
    if _active is not None:
        _active.stop_saving()
    _active = None
