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
  server SIGKILLs its multiprocessing children by PID before ``os._exit``.

The real-pool tests need ``ProcessPoolExecutor``, which the Bash sandbox
refuses; they skip there.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from ivy_lsp.infra.utils import async_subprocess, process
from ivy_lsp.infra.utils.process import exit_when_parent_dies

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[1]
# A worker still importing ivy_lsp exits only after its initializer runs.
_WORKER_EXIT_TIMEOUT_S = 30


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

    def test_the_default_wait_returns_false_without_a_parent(self, monkeypatch):
        import multiprocessing

        monkeypatch.setattr(multiprocessing, "parent_process", lambda: None)

        assert process._wait_for_parent_exit() is False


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


class TestKillMultiprocessingChildren:
    def _install(self, monkeypatch, children, kill):
        import multiprocessing

        monkeypatch.setattr(multiprocessing, "active_children", lambda: children)
        monkeypatch.setattr(
            async_subprocess,
            "os",
            SimpleNamespace(kill=kill, killpg=_never_killpg, getpgid=os.getpgid),
        )

    def test_sigkills_each_child_by_its_own_pid(self, monkeypatch):
        sent = []
        children = [SimpleNamespace(pid=111), SimpleNamespace(pid=222)]
        self._install(monkeypatch, children, lambda pid, sig: sent.append((pid, sig)))

        killed = async_subprocess.kill_multiprocessing_children()

        assert killed == 2
        assert sent == [(111, signal.SIGKILL), (222, signal.SIGKILL)]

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


def _never_killpg(*_args):
    raise AssertionError(
        "killpg would hit the server's own process group, or its launcher's"
    )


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
