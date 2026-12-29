"""A compiler manager whose subprocesses are faked, and what its waiters deliver.

Each submission's pipe is a ``Channel`` that the test finishes when it chooses.
"""

from __future__ import annotations

import dataclasses
import threading
import time
from contextlib import contextmanager
from typing import Any, Dict, List, Optional
from unittest.mock import patch

from ivy_lsp.core.compilation import compiler_manager as cm
from ivy_lsp.core.compilation.compiler_manager import CompilerManager
from ivy_lsp.core.compilation.ir import CompiledModuleIR

WAIT = 3.0  # seconds: the bound on every wait here


class Channel:
    """One submission's subprocess and pipe, as the parent sees them."""

    def __init__(self, harness: "CompileHarness") -> None:
        self.harness = harness
        self.filepath = ""
        self.started = threading.Event()
        self.ready = threading.Event()
        self.payload: Any = None
        self.start_count = 0
        self.start_error: Optional[BaseException] = None
        # start() blocks on the gate, as spawn's start() runs before is_alive()
        # can see the child; start_entered says it is in flight.
        self.start_gate: Optional[threading.Event] = None
        self.start_entered = threading.Event()
        self.kill_error: Optional[BaseException] = None
        self.killed = False
        self.dead = False
        self.finish_after: Optional[float] = None
        self.counted = False
        self.started_mono: Optional[float] = None
        self.finished_mono: Optional[float] = None

    def finish(self, payload: Any = None) -> None:
        """Make the parent's ``poll`` return; ``recv`` yields *payload*."""
        if payload is None:
            payload = CompiledModuleIR(success=True, source_file=self.filepath)
        if self.payload is None:
            self.payload = payload
        if self.finished_mono is None:
            self.finished_mono = time.monotonic()
        self.ready.set()


class ParentConn:
    """The pipe's end that the manager reads."""

    def __init__(self, channel: Channel) -> None:
        self.channel = channel

    def poll(self, timeout: float) -> bool:
        return self.channel.ready.wait(timeout)

    def recv(self) -> Any:
        payload = self.channel.payload
        if isinstance(payload, BaseException):
            raise payload
        return payload

    def close(self) -> None:
        self.channel.harness.closed(self.channel)


class ChildConn:
    """The pipe's end that a real child would write to."""

    def __init__(self, channel: Channel) -> None:
        self.channel = channel

    def close(self) -> None:
        pass


class _FakeProcess:
    """``multiprocessing.Process`` stand-in driven by its ``Channel``."""

    def __init__(self, channel: Channel) -> None:
        self.channel = channel
        self.pid: Optional[int] = None

    def start(self) -> None:
        if self.channel.start_error is not None:
            raise self.channel.start_error
        self.channel.start_entered.set()
        if self.channel.start_gate is not None:
            assert self.channel.start_gate.wait(WAIT), "start gate never opened"
        self.pid = 2**30  # no process has it, so no signal goes out
        self.channel.start_count += 1
        self.channel.started_mono = time.monotonic()
        self.channel.harness.started(self.channel)
        self.channel.started.set()
        if self.channel.finish_after is not None:
            timer = threading.Timer(self.channel.finish_after, self.channel.finish)
            timer.daemon = True
            timer.start()

    def is_alive(self) -> bool:
        ch = self.channel
        return ch.started.is_set() and not (ch.dead or ch.killed or ch.ready.is_set())

    def kill(self) -> None:
        if self.channel.kill_error is not None:
            raise self.channel.kill_error
        # What a killed child leaves on the pipe: end of file.
        self.channel.killed = True
        self.channel.payload = EOFError()
        self.channel.ready.set()

    terminate = kill

    def join(self, timeout: Optional[float] = None) -> None:
        pass


class CompileHarness:
    """Hands out channels, counts processes, records ``log_phase`` calls."""

    def __init__(self) -> None:
        self.channels: List[Channel] = []
        self.procs: List[_FakeProcess] = []
        self.records: List[Dict[str, Any]] = []
        self.plans: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()
        self.running = 0
        self.max_running = 0

    def plan(self, filepath: str, **options: Any) -> None:
        """Set *filepath*'s next submission's options (read at construction)."""
        self.plans[filepath] = options

    def pipe(self, duplex: bool = False):
        channel = Channel(self)
        self.channels.append(channel)
        return ParentConn(channel), ChildConn(channel)

    def process(self, target=None, args=(), daemon=None) -> _FakeProcess:
        channel = args[2].channel
        channel.filepath = args[1]
        for name, value in self.plans.pop(args[1], {}).items():
            setattr(channel, name, value)
        proc = _FakeProcess(channel)
        self.procs.append(proc)
        return proc

    def started(self, channel: Channel) -> None:
        with self._lock:
            channel.counted = True
            self.running += 1
            self.max_running = max(self.max_running, self.running)

    def closed(self, channel: Channel) -> None:
        with self._lock:
            if channel.counted:
                channel.counted = False
                self.running -= 1

    def procs_for(self, filepath: str) -> List[_FakeProcess]:
        return [p for p in self.procs if p.channel.filepath == filepath]

    def messages(self) -> List[str]:
        return [r["message"] for r in self.records]


class ResultCollector:
    """Callbacks that record ``(tag, ir, thread name)`` and can be waited on."""

    def __init__(self) -> None:
        self.calls: List[tuple] = []
        self._cond = threading.Condition()

    def callback(self, tag: str):
        def on_result(ir: CompiledModuleIR) -> None:
            with self._cond:
                self.calls.append((tag, ir, threading.current_thread().name))
                self._cond.notify_all()

        return on_result

    def of(self, tag: str) -> List[tuple]:
        with self._cond:
            return [c for c in self.calls if c[0] == tag]

    def wait(self, tag: str, count: int = 1, timeout: float = WAIT) -> List[tuple]:
        with self._cond:
            ok = self._cond.wait_for(
                lambda: len([c for c in self.calls if c[0] == tag]) >= count, timeout
            )
        assert ok, f"{tag!r} was not called back {count} time(s) within {timeout}s"
        return self.of(tag)

    def one(self, tag: str) -> CompiledModuleIR:
        """Wait for *tag*'s delivery; assert it ran on a compile waiter thread."""
        ((_, ir, thread),) = self.wait(tag)
        assert thread.startswith("ivy-compile-"), thread
        return ir


def join_waiters(timeout: float = WAIT) -> None:
    """Join every compile waiter thread, for *timeout* seconds in all."""
    deadline = time.monotonic() + timeout
    for thread in threading.enumerate():
        if thread.name.startswith("ivy-compile-"):
            thread.join(max(0.0, deadline - time.monotonic()))


@contextmanager
def compile_queue(**kwargs: Any):
    """Yield ``(manager, harness)`` with the subprocess faked out.

    Args:
        **kwargs: The manager's options.

    Yields:
        The pair. The exit finishes every compile and shuts the manager down.
    """
    harness = CompileHarness()
    mgr = CompilerManager(staging_dir=None, **kwargs)
    real = cm.log_phase

    def spy(logger, **record):
        harness.records.append(record)
        return real(logger, **record)

    try:
        with (
            patch.object(cm, "multiprocessing") as mp,
            patch.object(cm, "log_phase", side_effect=spy),
        ):
            ctx = mp.get_context.return_value
            ctx.Pipe = harness.pipe
            ctx.Process = harness.process
            try:
                yield mgr, harness
            finally:
                # Unwind every waiter before the patches go away; a start
                # still held at its gate is let through first.
                for channel in list(harness.channels):
                    if channel.start_gate is not None:
                        channel.start_gate.set()
                    channel.finish()
                join_waiters()
    finally:
        mgr.shutdown()


def wait_started(harness: CompileHarness, filepath: str, index: int = -1) -> None:
    """Wait until a compile's process has started.

    Args:
        harness: The harness that made it.
        filepath: The compiled file.
        index: Which of the file's processes; the last one by default.

    Raises:
        AssertionError: It did not start in ``WAIT`` seconds.
    """
    deadline = time.monotonic() + WAIT
    while time.monotonic() < deadline:
        procs = harness.procs_for(filepath)
        if procs and procs[index].channel.started.wait(0.01):
            return
    raise AssertionError(f"{filepath} never started")


def hold_in_start(
    mgr: CompilerManager, harness: CompileHarness, got: ResultCollector, filepath: str
) -> Channel:
    """Submit *filepath* and leave it inside ``start()``, holding its slot.

    Args:
        mgr: The compiler manager.
        harness: Its harness.
        got: What collects the result.
        filepath: The file.

    Returns:
        The submission's channel.
    """
    harness.plan(filepath, start_gate=threading.Event())  # nobody opens it
    mgr.compile_async("type t\n", filepath, got.callback(filepath))
    deadline = time.monotonic() + WAIT
    while not harness.procs_for(filepath) and time.monotonic() < deadline:
        time.sleep(0.01)
    channel = harness.procs_for(filepath)[0].channel
    assert channel.start_entered.wait(WAIT), f"{filepath} never entered start()"
    return channel


def on_disk(tmp_path, name: str, text: str) -> str:
    """Write *text* to *name* under *tmp_path*; return its path.

    A cache lookup by path reads the file, so a test that looks one up
    compiles a file that exists, holding the text the lookup should match.

    Args:
        tmp_path: The folder.
        name: The file's name.
        text: The file's text.

    Returns:
        The path.
    """
    path = tmp_path / name
    path.write_text(text)
    return str(path)


def as_stored(ir: CompiledModuleIR) -> CompiledModuleIR:
    """Return *ir* as the cache stores it: a delivered copy carries its order."""
    return dataclasses.replace(ir, submission_order=None)
