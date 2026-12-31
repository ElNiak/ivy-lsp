"""Shared async subprocess runner for Ivy CLI tools.

Provides bounded concurrency via ``asyncio.Semaphore`` and a clean
``SubprocessResult`` return type used by both the LSP and MCP servers.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import signal
import sys
import threading
import time
from dataclasses import dataclass, field
from multiprocessing.process import BaseProcess
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Sequence

from ivy_lsp.infra.config import get_config
from ivy_lsp.infra.observability import (
    LogCategory,
    ensure_call_id,
    get_call_id,
    get_logger,
    log_phase,
    timed_phase,
)
from ivy_lsp.infra.utils.child_python import child_environment

logger = get_logger(__name__)

# The attribute of an event loop that holds its slots for command-line runs.
_SEMAPHORE_ATTR = "_ivy_tool_semaphore"

# --- Global PID registry for subprocess lifecycle tracking ---
# pid -> its command's description, and whether it cleans up on SIGTERM
_pid_registry: Dict[int, tuple[str, bool]] = {}
# Reentrant: the signal handler that kills them runs on the main thread, which may
# be inside register_pid or unregister_pid at that moment.
_pid_lock = threading.RLock()


def register_pid(pid: int, description: str, *, cleans_up: bool = False) -> None:
    """Track a spawned subprocess PID.

    Args:
        pid: The process id.
        description: The command, for a reader.
        cleans_up: Whether the process removes on SIGTERM what no signal reaches,
            such as containers. :func:`kill_all_registered` then lets it do so,
            save on Windows, where SIGTERM ends a process at once.
    """
    with _pid_lock:
        _pid_registry[pid] = (description, cleans_up)


def unregister_pid(pid: int) -> None:
    """Remove a subprocess PID from tracking."""
    with _pid_lock:
        _pid_registry.pop(pid, None)


# One entry for each command that is being started, the thread that starts it. The
# command may run already, and is not registered yet.
_starting: List[int] = []

# Seconds a shutdown waits for such a start. Whoever asked this server to end may kill
# it after less than a second, before its clean-up is through.
START_WAIT_SECS = 0.25
_LOOK_FOR_STARTS_EVERY_SECS = 0.01


@contextlib.contextmanager
def _starting_a_command() -> Iterator[None]:
    """Mark this thread as starting a command, until that is registered."""
    here = threading.get_ident()
    with _pid_lock:
        _starting.append(here)
    try:
        yield
    finally:
        with _pid_lock:
            _starting.remove(here)


def starts_a_command_here() -> bool:
    """Whether the calling thread is starting a command that is not registered yet.

    A signal handler asks: :func:`kill_all_registered` would miss that command, and
    waiting here would keep the start from going on. It has the sweep run on another
    thread instead.

    Returns:
        True from before the command runs until it is registered.
    """
    with _pid_lock:
        return threading.get_ident() in _starting


def _await_starts_elsewhere() -> None:
    """Wait until no other thread starts a command, at most ``START_WAIT_SECS``."""
    here = threading.get_ident()
    deadline = time.monotonic() + START_WAIT_SECS
    while time.monotonic() < deadline:
        with _pid_lock:
            if all(thread == here for thread in _starting):
                return
        time.sleep(_LOOK_FOR_STARTS_EVERY_SECS)


def kill_all_registered() -> int:
    """Kill all tracked subprocesses via process-group SIGKILL.

    A command that another thread is starting may run and not be tracked yet. The
    start has a quarter of a second to end, so that this reaches it too; one that
    takes longer is missed. Each call waits anew: the Language Server's end makes two
    after a client's shutdown request.

    One registered with ``cleans_up`` gets SIGTERM instead and is not waited for:
    it goes on until it has cleaned up, also when this process is gone by then.
    Windows knows no such request and ends it at once.

    A tracked process that has ended, during the grace of :func:`terminate_tree`
    or :func:`terminate_workers` say, may have left others in the group it led;
    they are killed too. After one registered with ``cleans_up`` that holds only
    once it is collected: until then it takes the SIGTERM like one that runs, and
    what it left runs on.

    Safe to call from signal handlers (no logging, no async).
    Returns the number of processes successfully signalled.
    """
    _await_starts_elsewhere()
    with _pid_lock:
        registered = list(_pid_registry.items())
    killed = 0
    for pid, (_description, cleans_up) in registered:
        try:
            if cleans_up:
                try:
                    # Not its group: its clean-up may have begun, and the signal
                    # would end the command that it runs at that moment.
                    os.kill(pid, signal.SIGTERM)
                    killed += 1
                    continue
                except ProcessLookupError:
                    pass  # It has ended and was collected: only its group is left.
            if sys.platform != "win32":
                try:
                    group = os.getpgid(pid)
                except ProcessLookupError:
                    group = pid
                os.killpg(group, signal.SIGKILL)
            else:
                os.kill(pid, signal.SIGKILL)
            killed += 1
        except (ProcessLookupError, PermissionError, OSError):
            pass
    with _pid_lock:
        for pid, _ in registered:
            _pid_registry.pop(pid, None)
    return killed


def kill_multiprocessing_children() -> int:
    """SIGKILL every live ``multiprocessing`` child of this process.

    Covers what :func:`kill_all_registered` cannot: ``ProcessPoolExecutor``
    index workers and the compile worker. The server's exit path ends in
    ``os._exit``, which skips the ``concurrent.futures`` exit hook, so without
    this a pool running at exit is left behind as orphans. A child that leads
    a group of its own, as the compile worker does, is killed with its group;
    one that has ended is no child any more, and what it left is not reached here.
    Any other is killed by its own PID alone: it shares the server's group,
    which may be the launcher's own.

    Safe to call from signal handlers (no logging, no async).
    Returns the number of processes successfully signalled.
    """
    import multiprocessing

    try:
        children = multiprocessing.active_children()
    except (OSError, RuntimeError, ValueError):
        return 0
    killed = 0
    for child in children:
        if child.pid is None:
            continue
        try:
            if sys.platform != "win32" and os.getpgid(child.pid) == child.pid:
                os.killpg(child.pid, signal.SIGKILL)
            else:
                os.kill(child.pid, signal.SIGKILL)
            killed += 1
        except OSError:
            pass
    return killed


# Seconds a killed process has to be gone, and between two looks at it.
KILL_WAIT_SECS = 5.0
_LOOK_EVERY_SECS = 0.05


def _leads_its_group(pid: int) -> bool:
    """Whether *pid* leads a process group, which what it starts then joins.

    A process started in its own session does. One that shares this server's
    group does not, and a signal to that group would reach the server.
    """
    if sys.platform == "win32":
        return False
    try:
        return os.getpgid(pid) == pid
    except ProcessLookupError:
        # It has ended. What it started may still run in the group it led.
        return True


# Linux's list of processes; macOS has none.
PROCESS_LIST = "/proc"


def _all_listed_have_ended(pgid: int) -> bool:
    """Whether the system lists processes of the group *pgid*, and all have ended.

    An ended process stays listed, and in its group, until its parent collects it.
    In a container whose first process collects nothing, that is for good.
    """
    found = False
    try:
        pids = [name for name in os.listdir(PROCESS_LIST) if name.isdigit()]
    except OSError:
        return False
    for pid in pids:
        try:
            with open(os.path.join(PROCESS_LIST, pid, "stat"), "rb") as f:
                row = f.read()
        except OSError:
            continue  # Collected since the listing.
        # "pid (name) state parent group ..."; a name may hold spaces and brackets.
        state, _parent, group = row.rpartition(b")")[2].split()[:3]
        if int(group) == pgid:
            if state not in (b"Z", b"X"):
                return False
            found = True
    return found


def _group_runs(pgid: int) -> bool:
    """Whether a process of the group *pgid* still runs."""
    try:
        os.killpg(pgid, 0)
    except (ProcessLookupError, PermissionError):
        # macOS answers EPERM for a group whose processes have all ended and
        # were not collected yet.
        return False
    # Linux may take the signal for such a group.
    return not _all_listed_have_ended(pgid)


def _signal_tree(
    proc: asyncio.subprocess.Process | BaseProcess, group: bool, *, force: bool
) -> None:
    """Ask *proc*, or the whole group it leads, to end; with *force*, kill it."""
    if proc.pid is None:
        return  # It never started.
    try:
        if group:
            os.killpg(proc.pid, signal.SIGKILL if force else signal.SIGTERM)
        elif force:
            proc.kill()
        else:
            proc.terminate()
    except (ProcessLookupError, PermissionError):
        pass


async def _comes_true(condition: Callable[[], bool], within: float) -> bool:
    """Wait up to *within* seconds for *condition*; whether it came true."""
    deadline = time.monotonic() + within
    while not condition():
        if time.monotonic() >= deadline:
            return False
        await asyncio.sleep(_LOOK_EVERY_SECS)
    return True


async def terminate_tree(proc: asyncio.subprocess.Process, grace: float) -> bool:
    """End a process and the processes it started, with time to stop by themselves.

    SIGTERM goes to the process's group. What still runs after *grace* seconds is
    killed with SIGKILL and gets 5 s more to be gone; a WARNING names what is not.
    A process that does not lead its group is signalled alone, since the group is
    then its parent's. A process that left the group, by starting a session of its
    own, is not reached.

    A cancel while this waits ends the grace, not the kill: SIGKILL goes out and
    the cancel is raised again.

    Args:
        proc: The process. One that has already ended is fine: what it started
            may still run.
        grace: Seconds between SIGTERM and SIGKILL.

    Returns:
        Whether the process, and the group it led, are gone.

    Raises:
        asyncio.CancelledError: The caller was cancelled while this waited.
    """
    group = _leads_its_group(proc.pid)

    def gone() -> bool:
        return proc.returncode is not None and not (group and _group_runs(proc.pid))

    _signal_tree(proc, group, force=False)
    try:
        ended = await _comes_true(gone, grace)
    except asyncio.CancelledError:
        _signal_tree(proc, group, force=True)
        await _comes_true(gone, KILL_WAIT_SECS)
        raise
    if not ended:
        _signal_tree(proc, group, force=True)
        ended = await _comes_true(gone, KILL_WAIT_SECS)
    if not ended:
        logger.warning(
            "Process %s, or one it started, still runs %g s after SIGKILL",
            proc.pid,
            KILL_WAIT_SECS,
        )
    return ended


def terminate_workers(
    workers: Iterable[BaseProcess], grace: float
) -> list[BaseProcess]:
    """End ``multiprocessing`` children, each with the processes it started.

    What :func:`terminate_tree` does for a command, for a caller on a thread that
    may wait. All get SIGTERM at once, and share the *grace* and the 5 s after
    SIGKILL. A worker that does not lead a group is signalled alone. One that
    never started or has ended by itself is left alone, and what it started too.

    A worker that leads a group is registered with :func:`register_pid` until this
    returns. So a server that exits meanwhile also kills what an ended worker left.

    Args:
        workers: The processes. They are this process's children.
        grace: Seconds between SIGTERM and SIGKILL.

    Returns:
        Those that still run, or that started a process that does.
    """

    def runs(worker: BaseProcess) -> bool:
        pid = worker.pid
        return worker.is_alive() or (
            pid is not None and _leads_its_group(pid) and _group_runs(pid)
        )

    running = [w for w in workers if w.is_alive()]
    refused = []
    leaders: set[int] = set()
    try:
        for force, within in ((False, grace), (True, KILL_WAIT_SECS)):
            for worker in running:
                pid = worker.pid
                if pid is not None and _leads_its_group(pid):
                    leaders.add(pid)
                    register_pid(pid, "a worker that is being ended")
                try:
                    (worker.kill if force else worker.terminate)()
                except OSError as exc:
                    logger.debug("Could not signal process %s: %s", pid, exc)
                    refused.append(worker)  # Waiting for it would not end it.
                    continue
                if pid in leaders:
                    _signal_tree(worker, True, force=force)
            deadline = time.monotonic() + within
            while running := [w for w in running if w not in refused and runs(w)]:
                if time.monotonic() >= deadline:
                    break
                time.sleep(_LOOK_EVERY_SECS)
        return running + [w for w in refused if runs(w)]
    finally:
        for pid in leaders:
            unregister_pid(pid)


# The write end of each command's input, kept open while the command runs.
_held_inputs: Dict[asyncio.subprocess.Process, int] = {}

# In front of a Python program: a thread that waits for the end of its input, then
# kills the group the program leads. A program that leads none ends alone, so that
# it never signals the group of whoever ran its command line by hand.
_END_WITH_THE_INPUT = (
    "import os, signal, threading; "
    "threading.Thread(target=lambda: os.read(0, 1) or ("
    "os.killpg(0, signal.SIGKILL) if os.getpgrp() == os.getpid() else os._exit(1)"
    "), daemon=True).start(); "
)


def ending_with_server(cmd: Sequence[str]) -> List[str]:
    """Make a Python program end by itself, with what it started, once this server dies.

    :func:`start_or_terminate` gives a command an input whose other end only this
    server holds. The system closes that end when the server is gone, however it
    died, SIGKILL included. The program then kills its own group from within, so
    no process id is kept or read, and none that was given to another process
    since can be hit. What a program leaves running after its own end is not
    reached. The thread runs while the program computes in Python, and while Z3
    solves.

    The program must leave its standard input alone. On Windows, which has no
    process groups, the command is returned as it is.

    Args:
        cmd: ``[interpreter, "-c", program, ...]``.

    Returns:
        The command to start instead.
    """
    interpreter, flag, program, *arguments = cmd
    if sys.platform != "win32":
        program = _END_WITH_THE_INPUT + program
    return [interpreter, flag, program, *arguments]


async def start_or_terminate(
    cmd: Sequence[str],
    *,
    grace: float,
    cwd: Optional[str] = None,
    env: Optional[Dict[str, str]] = None,
    cleans_up: bool = False,
) -> asyncio.subprocess.Process:
    """Start a command that leads a group of its own, its output and errors piped.

    A cancel can land when the command already runs and asyncio is still setting up
    its pipes. asyncio then kills the command alone, and waits until what that one
    started has closed them. Here the start is finished first, and the command and
    what it started are ended with :func:`terminate_tree`.

    The process is registered with :func:`register_pid`, so a shutdown reaches it,
    also while it is ended here. One that comes as the command starts waits for the
    registration (:func:`kill_all_registered`). A caller that gets the process
    unregisters it.

    Its standard input is not this server's: nothing is ever written to it, and it
    ends when :func:`communicate_or_terminate` returns or this server dies. A
    program made by :func:`ending_with_server` watches it for that.

    Args:
        cmd: The command and its arguments.
        grace: Seconds between SIGTERM and SIGKILL when it is ended.
        cwd: The working directory.
        env: The environment; None inherits this process's. Either way the command
            imports nothing from the folder that it runs in
            (:func:`~ivy_lsp.infra.utils.child_python.child_environment`).
        cleans_up: As :func:`register_pid` takes it: a shutdown asks the command
            to end and does not kill it.

    Returns:
        The process.

    Raises:
        OSError: The command could not be started.
        asyncio.CancelledError: The caller was cancelled.
    """

    async def start() -> asyncio.subprocess.Process:
        with _starting_a_command():
            its_end, held_end = os.pipe()  # No child inherits the one held here.
            try:
                proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdin=its_end,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    cwd=cwd,
                    env=child_environment(env),
                    start_new_session=(sys.platform != "win32"),
                )
            except BaseException:
                os.close(held_end)
                raise
            finally:
                os.close(its_end)
            _held_inputs[proc] = held_end
            description = " ".join(str(c) for c in cmd)
            register_pid(proc.pid, description, cleans_up=cleans_up)
            return proc

    starting = asyncio.ensure_future(start())
    try:
        await asyncio.wait({starting})
    except asyncio.CancelledError:
        try:
            proc = await starting
            try:
                await communicate_or_terminate(proc, timeout=0, grace=grace)
            finally:
                unregister_pid(proc.pid)
        except OSError as exc:
            logger.debug("%s did not start, and was cancelled: %s", cmd[0], exc)
        raise
    return starting.result()


async def communicate_or_terminate(
    proc: asyncio.subprocess.Process, *, timeout: float, grace: float
) -> tuple[bytes, bytes, bool]:
    """Read a process to its end, and end it past *timeout* or on a cancel.

    A process that is cut short is ended with :func:`terminate_tree`, which says
    what it reaches, before this returns or raises. After one that ends by itself
    nothing is signalled, so what it started may run on. The output is read all
    the while, so a process that prints as it stops is never held up by a full
    pipe. The input :func:`start_or_terminate` gave it ends as this returns or
    raises, not before: a run that is cut short has its whole grace.

    Args:
        proc: The process, its output and errors piped.
        timeout: Seconds it may run.
        grace: Seconds between SIGTERM and SIGKILL when it is ended.

    Returns:
        ``(stdout, stderr, timed_out)``. A run that timed out gives what it had
        printed; an intractable model otherwise reports neither how far it got
        nor which isolate stalled.

    Raises:
        asyncio.CancelledError: The caller was cancelled; the output is dropped.
    """
    # asyncio.wait() leaves the same communicate() call running past the timeout
    # and past a cancel. Ending the process closes the pipe write-ends, which
    # ends that call.
    comm = asyncio.ensure_future(proc.communicate())
    try:
        done, _ = await asyncio.wait({comm}, timeout=timeout)
        if done:
            return *comm.result(), False
        await terminate_tree(proc, grace)
        done, _ = await asyncio.wait({comm}, timeout=KILL_WAIT_SECS)
        if done:
            return *comm.result(), True
        logger.warning(
            "Process %s left its output open; a process it started may be orphaned",
            proc.pid,
        )
        comm.cancel()
        return b"", b"", True
    except asyncio.CancelledError:
        await terminate_tree(proc, grace)
        comm.cancel()
        raise
    finally:
        held_end = _held_inputs.pop(proc, None)
        if held_end is not None:
            os.close(held_end)


@dataclass(frozen=True)
class SubprocessResult:
    """Clean return type for Ivy subprocess invocations."""

    success: bool
    message: str
    output_lines: List[str] = field(default_factory=list)
    duration: float = 0.0
    returncode: Optional[int] = None


def loop_semaphore(attribute: str) -> asyncio.Semaphore:
    """Return the current event loop's semaphore of one kind of slot.

    Each event loop gets its own ``asyncio.Semaphore`` instance (since
    asyncio primitives are not thread-safe across loops), with as many
    slots as ``max_concurrent_tools``, set via the
    ``IVY_LSP_MAX_CONCURRENT_TOOLS`` env var (default: 4).

    The semaphore is created lazily per loop on first call and reused
    thereafter, until the configured limit changes: the next call then
    makes a new one. A caller that holds or waits for a slot of the old
    one stays with it, so until those are done more callers than the new
    limit can hold one at once.

    Args:
        attribute: The attribute of the loop that holds this kind's semaphore.

    Returns:
        The semaphore, with as many slots as the configured limit.

    Raises:
        RuntimeError: No event loop is running.
    """
    limit = get_config().max_concurrent_tools
    loop = asyncio.get_running_loop()

    kept = getattr(loop, attribute, None)
    if kept is None or kept[0] != limit:
        kept = (limit, asyncio.Semaphore(limit))
        # On the loop itself, so that the two go together. A semaphore that ever
        # had a waiter refers to its loop: a table of the module, even one with
        # weak keys, would then keep both for good.
        setattr(loop, attribute, kept)
    return kept[1]


def get_tool_semaphore() -> asyncio.Semaphore:
    """Return the slots of the current event loop for Ivy's command-line runs.

    Returns:
        The loop's semaphore for them (:func:`loop_semaphore`).

    Raises:
        RuntimeError: No event loop is running.
    """
    return loop_semaphore(_SEMAPHORE_ATTR)


async def run_ivy_subprocess(
    cmd: Sequence[str],
    *,
    name: Optional[str] = None,
    timeout: float = 120.0,
    cwd: Optional[str] = None,
    env: Optional[Dict[str, str]] = None,
    use_semaphore: bool = True,
) -> SubprocessResult:
    """Run an Ivy CLI tool as an async subprocess.

    A run past its *timeout*, and a run whose caller is cancelled, is ended with
    the processes it started, by :func:`terminate_tree`, before this returns or
    raises, so it gives its concurrency slot back only then. ``cancel_grace`` is
    the time it has to stop by itself.

    Args:
        cmd: Command and arguments (any argv, e.g.
            ``[sys.executable, "-c", "...", "file.ivy"]``).
        name: Display name for the spawn phase.  Defaults
            to ``cmd[0]``; set it when ``cmd[0]`` is the interpreter and says
            nothing about the tool.
        timeout: Maximum wall-clock seconds before the process is ended.
        cwd: Working directory for the subprocess.
        env: Environment variables (``None`` inherits the current env).
        use_semaphore: When ``True`` (default), take one of the event loop's
            slots (:func:`get_tool_semaphore`) before spawning.  Set to ``False``
            for lightweight tools (e.g. ``ivy_show``) where blocking
            on the semaphore would add unnecessary latency.

    Returns:
        A :class:`SubprocessResult` with success flag, combined output
        lines, duration, and return code.

    Raises:
        asyncio.CancelledError: The caller was cancelled. The run's output is
            discarded.
    """
    start = time.monotonic()
    display = name or (cmd[0] if cmd else "unknown")
    call_id = ensure_call_id("subproc")
    grace = get_config().cancel_grace

    async def _run() -> SubprocessResult:
        with timed_phase(
            logger,
            category=LogCategory.PERFORMANCE,
            phase="subprocess",
            name=f"spawn:{display}",
            channel="tool",
            payload={"call_id": call_id, "cwd": cwd, "cmd": list(cmd)},
        ):
            try:
                proc = await start_or_terminate(cmd, grace=grace, cwd=cwd, env=env)
            except FileNotFoundError:
                return SubprocessResult(
                    success=False,
                    message=f"{cmd[0]} not found on PATH",
                    duration=time.monotonic() - start,
                )

        try:
            stdout, stderr, timed_out = await communicate_or_terminate(
                proc, timeout=timeout, grace=grace
            )
        finally:
            unregister_pid(proc.pid)

        if timed_out:
            partial = (stderr + stdout).decode("utf-8", errors="replace")
            return SubprocessResult(
                success=False,
                message=f"Timed out after {timeout}s",
                output_lines=partial.splitlines(),
                duration=time.monotonic() - start,
            )

        stdout_text = stdout.decode("utf-8", errors="replace")
        stderr_text = stderr.decode("utf-8", errors="replace")
        output_lines = (stderr_text + stdout_text).splitlines()
        ok = proc.returncode == 0

        return SubprocessResult(
            success=ok,
            message="OK" if ok else f"Exit code {proc.returncode}",
            output_lines=output_lines,
            duration=time.monotonic() - start,
            returncode=proc.returncode,
        )

    if use_semaphore:
        queue_t0 = time.monotonic()
        async with get_tool_semaphore():
            wait_ms = (time.monotonic() - queue_t0) * 1000
            log_phase(
                logger,
                category=LogCategory.PERFORMANCE,
                phase="subprocess",
                message="Subprocess semaphore acquired",
                data={
                    "call_id": get_call_id(),
                    "cmd": list(cmd),
                    "wait_ms": round(wait_ms, 2),
                },
                level=logging.DEBUG,
            )
            result = await _run()
    else:
        result = await _run()

    log_phase(
        logger,
        category=LogCategory.PERFORMANCE,
        phase="subprocess",
        message="Subprocess finished",
        data={
            "call_id": get_call_id(),
            "cmd": list(cmd),
            "success": result.success,
            "returncode": result.returncode,
            "duration_ms": round(result.duration * 1000, 2),
        },
        level=logging.INFO,
    )
    return result
