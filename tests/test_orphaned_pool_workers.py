"""Index pool workers never outlive the server that spawned them.

On 2026-10-11, 21 ``ProcessPoolExecutor`` workers and resource trackers were
found re-parented to PID 1, days after their servers died. A server's signal
path ends in ``os._exit``, which skips the ``concurrent.futures`` exit hook,
and a spawn-mode worker holds both ends of its call-queue pipe, so it blocks
on its queue forever. Two fixes, each tested here:

- ``exit_when_parent_dies``, started by ``worker_init``: the worker waits on
  its parent's sentinel and exits once the parent is gone (covers SIGKILL,
  and a parent that died while the worker was still importing).
- ``kill_multiprocessing_children``, called by ``_cleanup_and_exit``: the
  server SIGKILLs its multiprocessing children before ``os._exit``, by PID, or
  by group where a child leads one.

The real-pool tests need ``ProcessPoolExecutor``, which the Bash sandbox
refuses; they skip there.
"""

from __future__ import annotations

import multiprocessing
import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
from concurrent.futures import BrokenExecutor, Future
from pathlib import Path
from types import SimpleNamespace

import pytest

from ivy_lsp.infra.utils import async_subprocess, process
from ivy_lsp.infra.utils.process import (
    exit_when_parent_dies,
    no_worker_left,
    submit_to_pool,
    wait_in_pool,
)

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[1]
# A worker still importing ivy_lsp exits only after its initializer runs.
_WORKER_EXIT_TIMEOUT_S = 30


class TestTheBlockOfAPool:
    """The thread that manages a pool ends its workers; here it never can."""

    @pytest.mark.parametrize("started", [False, True], ids=["refused", "ended-early"])
    def test_a_worker_that_nothing_manages_is_ended(self, started):
        worker = multiprocessing.get_context("spawn").Process(
            target=time.sleep, args=(60,)
        )
        worker.start()
        manager = threading.Thread(target=lambda: None)
        if started:
            manager.start()
        pool = SimpleNamespace(
            _executor_manager_thread=manager,
            _processes={worker.pid: worker},
            shutdown=lambda *, wait, cancel_futures: manager.join() if wait else None,
        )
        try:
            with no_worker_left(pool):
                pass
            assert not worker.is_alive()
        finally:
            worker.kill()
            worker.join()


class TestTheThreadThatManagesAPool:
    """What the three functions make of it, while it runs and once it has ended."""

    @pytest.fixture
    def running(self):
        end = threading.Event()
        manager = threading.Thread(target=end.wait, daemon=True)
        manager.start()
        yield manager
        end.set()
        manager.join()

    @pytest.fixture
    def ended(self):
        manager = threading.Thread(target=lambda: None)
        manager.start()
        manager.join()
        return manager

    def test_it_is_left_to_end_its_workers(self, running):
        waited = []
        pool = SimpleNamespace(
            _executor_manager_thread=running,
            _processes={},
            shutdown=lambda *, wait, cancel_futures: waited.append(wait),
        )
        with no_worker_left(pool):
            pass
        assert waited == [True]

    def test_a_result_that_came_before_it_ended_is_kept(self, ended):
        pool = SimpleNamespace(_executor_manager_thread=ended)
        done: Future = Future()
        done.set_result(None)
        assert wait_in_pool(pool, done) is True
        with pytest.raises(BlockingIOError):
            wait_in_pool(pool, Future(), 5)

    def test_a_wait_ends_when_it_ends_during_the_wait(self):
        manager = threading.Thread(target=time.sleep, args=(0.2,), daemon=True)
        manager.start()
        pool = SimpleNamespace(_executor_manager_thread=manager)
        start = time.monotonic()
        with pytest.raises(BlockingIOError):
            wait_in_pool(pool, Future(), 8)
        assert time.monotonic() - start < 4

    def test_a_wait_lasts_as_long_as_it_was_told(self, running):
        pool = SimpleNamespace(_executor_manager_thread=running)
        start = time.monotonic()
        assert wait_in_pool(pool, Future(), 1.2) is False
        assert time.monotonic() - start >= 1.2

    def test_no_call_is_handed_out_once_it_has_ended(self, ended):
        """After some 16,000 calls that nobody took, the real pool waits for ever."""
        taken = []
        pool = SimpleNamespace(
            _executor_manager_thread=ended, _shutdown_thread=False, submit=taken.append
        )
        with pytest.raises(BlockingIOError):
            submit_to_pool(pool, os.getpid)
        assert taken == []

    @pytest.mark.parametrize("error", [BrokenExecutor(), RuntimeError("shutdown")])
    def test_a_broken_or_closed_pool_says_so_itself(self, ended, error):
        def submit(_call):
            raise error

        pool = SimpleNamespace(
            _executor_manager_thread=ended, _shutdown_thread=True, submit=submit
        )
        with pytest.raises(type(error)) as caught:
            submit_to_pool(pool, os.getpid)
        assert caught.value is error


class TestExitWhenParentDies:
    @pytest.fixture
    def has_parent(self, monkeypatch):
        import multiprocessing

        monkeypatch.setattr(multiprocessing, "parent_process", lambda: object())

    def test_exits_once_the_parent_is_gone(self, has_parent):
        exits = []

        thread = exit_when_parent_dies(
            wait_for_parent_exit=lambda: True, exit_=exits.append
        )
        assert thread is not None
        thread.join(timeout=5)

        assert not thread.is_alive()
        assert exits == [0]
        assert thread.daemon

    def test_does_not_exit_when_there_is_no_parent_to_watch(self, has_parent):
        exits = []

        thread = exit_when_parent_dies(
            wait_for_parent_exit=lambda: False, exit_=exits.append
        )
        assert thread is not None
        thread.join(timeout=5)

        assert exits == []

    def test_starts_nothing_outside_a_multiprocessing_child(self, monkeypatch):
        import multiprocessing

        monkeypatch.setattr(multiprocessing, "parent_process", lambda: None)

        assert exit_when_parent_dies(exit_=_never_exit) is None

    def test_the_default_wait_ends_nothing_without_a_parent(self, monkeypatch):
        """No parent when the wait looks for one: the wait returns, nothing exits."""
        import multiprocessing

        answers = iter([object(), None])
        monkeypatch.setattr(multiprocessing, "parent_process", lambda: next(answers))
        errors = []
        monkeypatch.setattr(threading, "excepthook", errors.append)
        exits = []

        thread = exit_when_parent_dies(exit_=exits.append)
        assert thread is not None
        thread.join(timeout=5)

        assert not thread.is_alive()
        assert errors == []
        assert exits == []


def _never_exit(code):
    raise AssertionError(f"exit({code}) called")


class TestWorkerInitStartsTheWatchdog:
    def test_worker_init_starts_the_watchdog(self, monkeypatch):
        started = []
        monkeypatch.setattr(
            process, "exit_when_parent_dies", lambda: started.append(True)
        )

        process.worker_init(list(sys.path))

        assert started == [True]

    def test_worker_init_never_raises_when_the_watchdog_fails(
        self, monkeypatch, caplog
    ):
        def _refused():
            raise RuntimeError("can't start new thread")

        monkeypatch.setattr(process, "exit_when_parent_dies", _refused)

        with caplog.at_level("WARNING", logger=process.logger.name):
            process.worker_init(list(sys.path))

        assert "could not start its parent watchdog" in caplog.text


def _never_killpg(*_args):
    raise AssertionError(
        "killpg would hit the server's own process group, or its launcher's"
    )


class TestKillMultiprocessingChildren:
    def _install(self, monkeypatch, children, kill, leads=(), killpg=_never_killpg):
        """Have *children* running; those whose PID is in *leads* lead a group."""
        import multiprocessing

        monkeypatch.setattr(multiprocessing, "active_children", lambda: children)
        monkeypatch.setattr(
            async_subprocess,
            "os",
            SimpleNamespace(
                kill=kill, killpg=killpg, getpgid=lambda p: p if p in leads else 7
            ),
        )

    def test_sigkills_each_child_by_its_own_pid(self, monkeypatch):
        sent = []
        children = [SimpleNamespace(pid=111), SimpleNamespace(pid=222)]
        self._install(monkeypatch, children, lambda pid, sig: sent.append((pid, sig)))

        killed = async_subprocess.kill_multiprocessing_children()

        assert killed == 2
        assert sent == [(111, signal.SIGKILL), (222, signal.SIGKILL)]

    def test_sigkills_the_group_that_a_child_leads(self, monkeypatch):
        """As the compile worker does; the server's own group is another."""
        sent = []
        children = [SimpleNamespace(pid=111), SimpleNamespace(pid=222)]
        self._install(
            monkeypatch,
            children,
            lambda pid, sig: sent.append(("one", pid, sig)),
            leads={222},
            killpg=lambda group, sig: sent.append(("group", group, sig)),
        )

        assert async_subprocess.kill_multiprocessing_children() == 2
        assert sent == [("one", 111, signal.SIGKILL), ("group", 222, signal.SIGKILL)]

    def test_skips_an_unstarted_child_and_survives_a_gone_one(self, monkeypatch):
        sent = []

        def _kill(pid, sig):
            if pid == 333:
                raise ProcessLookupError(pid)
            sent.append(pid)

        children = [
            SimpleNamespace(pid=None),
            SimpleNamespace(pid=333),
            SimpleNamespace(pid=444),
        ]
        self._install(monkeypatch, children, _kill)

        killed = async_subprocess.kill_multiprocessing_children()

        assert killed == 1
        assert sent == [444]

    def test_returns_zero_when_listing_children_fails(self, monkeypatch):
        import multiprocessing

        def _broken():
            raise OSError("poll failed")

        monkeypatch.setattr(multiprocessing, "active_children", _broken)

        assert async_subprocess.kill_multiprocessing_children() == 0


_CHILD = textwrap.dedent(
    """
    import multiprocessing
    import os
    import signal
    import sys
    from concurrent.futures import ProcessPoolExecutor

    from ivy_lsp.infra.utils.process import worker_init

    if __name__ == "__main__":  # spawn workers re-import this script
        pool = ProcessPoolExecutor(
            max_workers=2,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=worker_init,
            initargs=(list(sys.path),),
        )
        futures = [pool.submit(os.getpid) for _ in range(4)]
        if sys.argv[1] == "early_sigkill":
            # Die while the workers are still importing, before worker_init.
            pids = sorted(p.pid for p in multiprocessing.active_children())
        else:
            pids = sorted({f.result() for f in futures})
        print(" ".join(map(str, pids)), flush=True)
        if sys.argv[1] in ("sigkill", "early_sigkill"):
            os.kill(os.getpid(), signal.SIGKILL)
        os._exit(0)
    """
)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _read_line(stream, timeout_s: float) -> str:
    """Read one line, or return "" once *timeout_s* passes.

    Never waits for EOF: orphaned workers inherit the pipe and would hold it
    open as long as they live.
    """
    import selectors

    with selectors.DefaultSelector() as sel:
        sel.register(stream, selectors.EVENT_READ)
        if not sel.select(timeout=timeout_s):
            return ""
    return stream.readline()


@pytest.mark.slow
class TestRealPoolWorkersDieWithTheirParent:
    @pytest.mark.parametrize("how", ["os_exit", "sigkill", "early_sigkill"])
    def test_workers_exit_after_the_parent_dies(self, tmp_path, how):
        script = tmp_path / "pool_child.py"
        script.write_text(_CHILD)
        stderr_path = tmp_path / "stderr.txt"
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(
            [str(_REPO_ROOT), env.get("PYTHONPATH", "")]
        )
        with open(stderr_path, "w") as stderr:
            # Own session, so the finally can reap the child's whole group,
            # workers included, even when their PIDs were never printed.
            proc = subprocess.Popen(
                [sys.executable, str(script), how],
                stdout=subprocess.PIPE,
                stderr=stderr,
                text=True,
                env=env,
                cwd=str(tmp_path),
                start_new_session=True,
            )
        assert proc.stdout is not None
        try:
            line = _read_line(proc.stdout, timeout_s=120)
            proc.wait(timeout=30)
            err = stderr_path.read_text()
            if "PermissionError" in err or "Operation not permitted" in err:
                pytest.skip("ProcessPoolExecutor refused here (Bash sandbox)")
            pids = [int(p) for p in line.split()]
            assert pids, err

            deadline = time.monotonic() + _WORKER_EXIT_TIMEOUT_S
            while time.monotonic() < deadline and any(_alive(p) for p in pids):
                time.sleep(0.2)
            survivors = [p for p in pids if _alive(p)]
            assert survivors == [], f"orphaned pool workers still alive: {survivors}"
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                pass
            proc.stdout.close()
            if proc.poll() is None:
                proc.kill()
                proc.wait()
