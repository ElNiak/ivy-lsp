"""Stand-ins for ``ProcessPoolExecutor`` that fail, or are slow, once started.

A sandbox refuses real process pools, so a test puts one of these in place of the
class. One that reads files reads them in this process, with the function a worker
runs. A test of a real pool asks :func:`process_pool_refusal` first.
"""

from __future__ import annotations

import multiprocessing
import os
import threading
import time
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from threading import Thread  # kept: a test can replace ``threading.Thread``


def _file_of(args: tuple, kwargs: dict) -> str:
    """The file a pool was handed: the call's first argument, or ``filepath``."""
    return args[0] if args else kwargs["filepath"]


def process_pool_refusal() -> Exception | None:
    """Return why no process pool can start on this machine, or None if one can.

    Starts one worker as the indexes start theirs. Only a refusal to make the pool
    or to start the worker is returned: what a started worker does is not judged
    here.

    Returns:
        The refusal, or None.
    """
    try:
        pool = ProcessPoolExecutor(
            max_workers=1, mp_context=multiprocessing.get_context("spawn")
        )
    except (OSError, NotImplementedError) as exc:
        return exc
    with pool:
        try:
            pool.submit(os.getpid)
        except OSError as exc:
            return exc
    return None


class PoolRefusedItsThread:
    """A pool that is made, and whose managing thread the system refuses.

    As the real one, it reads no file, and then it can be ended only by a shutdown
    that does not wait for that thread. A subclass gives other ``words``.
    """

    words = "can't start new thread"

    def __init__(self, **_options) -> None:
        self._executor_manager_thread: Thread | None = None

    def __enter__(self):  # noqa: D105
        return self

    def __exit__(self, *_exc_info) -> bool:  # noqa: D105
        self.shutdown()
        return False

    def submit(self, *_args, **_kwargs) -> Future:
        self._executor_manager_thread = Thread()
        raise RuntimeError(self.words)

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        if wait and self._executor_manager_thread is not None:
            self._executor_manager_thread.join()
        self._executor_manager_thread = None


class PoolRefusedItsQueueThread:
    """A pool whose managing thread ends, as the system refused it the other one.

    It takes every file and reads none. The thread ends after half a second, so a few
    files are handed out by then. A wait that looks at a file alone never returns with
    the real pool; here it gets an error after ten seconds.
    """

    def __init__(self, **_options) -> None:
        self._executor_manager_thread = Thread(target=time.sleep, args=(0.5,))
        self._executor_manager_thread.start()
        self._taken: list[Future] = []
        self._closed = threading.Event()
        Thread(target=self._fail_when_still_open, daemon=True).start()

    def _fail_when_still_open(self) -> None:
        if not self._closed.wait(10.0):
            for future in self._taken:
                future.set_exception(AssertionError("no thread manages the pool"))

    def __enter__(self):  # noqa: D105
        return self

    def __exit__(self, *_exc_info) -> bool:  # noqa: D105
        self.shutdown()
        return False

    def submit(self, *_args, **_kwargs) -> Future:
        self._taken.append(Future())
        return self._taken[-1]

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        self._closed.set()


def failing_pool(error: Exception, *, reads: int = 0, takes: int | None = None) -> type:
    """Make a pool that reads its first files, then fails every later one.

    Args:
        error: What a later file's result, and a refused hand-out, raises.
        reads: How many files are read before the pool fails.
        takes: How many files are taken before ``submit`` raises; every file when
            ``None``.

    Returns:
        The class. Its list ``read`` names the files the pool read.
    """

    class _FailingPool:
        read: list[str] = []

        def __init__(self, **_options) -> None:
            self._taken = 0

        def __enter__(self):
            return self

        def __exit__(self, *_exc_info) -> bool:
            return False

        def submit(self, call, *args, **kwargs) -> Future:
            if self._taken == takes:
                raise error
            self._taken += 1
            future: Future = Future()
            if len(self.read) < reads:
                self.read.append(_file_of(args, kwargs))
                future.set_result(call(*args, **kwargs))
            else:
                future.set_exception(error)
            return future

        def shutdown(self, **_options) -> None:
            """No worker is left to end."""

    return _FailingPool


class _HeldPool(ThreadPoolExecutor):
    """A pool of one worker that holds its first file until it is released.

    The pool's shutdown releases it too. A subclass gives its own ``read`` and
    ``released``.
    """

    read: list[str]
    released: threading.Event

    def __init__(self, **_options) -> None:
        super().__init__(max_workers=1)
        self._holding = threading.Event()

    def submit(self, call, *args, **kwargs) -> Future:
        def run():
            self._holding.set()
            self.released.wait(30)
            self.released.set()  # not released in time: the later files do not wait
            self.read.append(_file_of(args, kwargs))
            return call(*args, **kwargs)

        future = super().submit(run)
        # A shutdown before the worker holds the first file would drop that one too.
        self._holding.wait(30)
        return future

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        super().shutdown(wait=False, cancel_futures=cancel_futures)
        self.released.set()
        super().shutdown(wait=wait)


def pool_with_a_slow_worker() -> type:
    """Make a pool of one worker that holds its first file until it is released.

    Returns:
        The class. Its list ``read`` names the files the pool read, and its event
        ``released`` lets the worker go on.
    """

    class _SlowPool(_HeldPool):
        read: list[str] = []
        released = threading.Event()

    return _SlowPool


def pool_refused_a_later_worker(takes: int, refusal: Exception | None = None) -> type:
    """Make a pool of one worker that is refused another after *takes* files.

    The worker holds its first file until the pool is told to shut down, so the
    other files taken are still waiting for it then.

    Args:
        takes: How many files are taken before ``submit`` raises.
        refusal: What ``submit`` raises; a ``BlockingIOError`` when ``None``.

    Returns:
        The class. Its list ``read`` names the files the pool read.
    """

    class _RefusedPool(_HeldPool):
        read: list[str] = []
        released = threading.Event()

        def __init__(self, **options) -> None:
            super().__init__(**options)
            self._taken = 0

        def submit(self, call, *args, **kwargs) -> Future:
            if self._taken == takes:
                raise refusal or BlockingIOError("no more processes")
            self._taken += 1
            return super().submit(call, *args, **kwargs)

    return _RefusedPool
