"""Tests for ivy_lsp.infra.utils.async_subprocess."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import multiprocessing
import os
import signal
import subprocess
import sys
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from ivy_lsp.infra.config import reset_config
from ivy_lsp.infra.utils.async_subprocess import (
    START_WAIT_SECS,
    SubprocessResult,
    communicate_or_terminate,
    get_tool_semaphore,
    kill_all_registered,
    register_pid,
    run_ivy_subprocess,
    start_or_terminate,
    starts_a_command_here,
    terminate_tree,
    terminate_workers,
)
from tests.helpers.stand_in_runs import LEAVES_A_CHILD, STUBBORN, TIDY
from tests.helpers.started_threads import wait_until_collected

#: On SIGTERM the command cleans up with a command of its own, whose failure it notes
#: by leaving no file ``tidied``; a later SIGTERM of its own does nothing. The brackets
#: keep that failure apart from the signal: dash, Linux's ``sh``, gives a command that
#: ended while a signal came the exit status 143, whatever its own was.
CLEANS_UP_WITH_A_COMMAND = (
    'trap \'trap : TERM; echo > "{folder}/cleaning"; '
    '(sleep 0.5 && echo done > "{folder}/tidied"); exit 0\' TERM\n'
    "sleep 60 &\n{note}\nwait\n"
)

# ---------------------------------------------------------------------------
# SubprocessResult dataclass
# ---------------------------------------------------------------------------


class TestSubprocessResult:
    def test_frozen(self):
        r = SubprocessResult(success=True, message="OK")
        with pytest.raises(AttributeError):
            r.success = False  # type: ignore[misc]

    def test_defaults(self):
        r = SubprocessResult(success=False, message="fail")
        assert r.output_lines == []
        assert r.duration == 0.0
        assert r.returncode is None


# ---------------------------------------------------------------------------
# Semaphore
# ---------------------------------------------------------------------------


_LIMIT_ENV = "IVY_LSP_MAX_CONCURRENT_TOOLS"


def _configure_limit(monkeypatch, value: str | None) -> None:
    """Configure *value* as the limit; None leaves the variable unset."""
    if value is None:
        monkeypatch.delenv(_LIMIT_ENV, raising=False)
    else:
        monkeypatch.setenv(_LIMIT_ENV, value)
    reset_config()


async def _slots(sem: asyncio.Semaphore) -> int:
    """How many callers *sem* lets in at once; all of them leave again."""
    taken = 0
    while not sem.locked():
        await sem.acquire()
        taken += 1
    for _ in range(taken):
        sem.release()
    return taken


async def _semaphore_of_this_loop() -> asyncio.Semaphore:
    return get_tool_semaphore()


async def _slots_of_this_loop() -> int:
    """How many callers this event loop's semaphore lets in at once."""
    return await _slots(get_tool_semaphore())


class TestGetToolSemaphore:
    async def test_returns_semaphore(self):
        sem = get_tool_semaphore()
        assert isinstance(sem, asyncio.Semaphore)

    async def test_default_limit(self, monkeypatch):
        _configure_limit(monkeypatch, None)

        assert await _slots(get_tool_semaphore()) == 4

    async def test_env_override(self, monkeypatch):
        _configure_limit(monkeypatch, "2")

        assert await _slots(get_tool_semaphore()) == 2

    async def test_minimum_one(self, monkeypatch):
        _configure_limit(monkeypatch, "0")

        assert await _slots(get_tool_semaphore()) == 1

    async def test_a_changed_limit_leaves_the_runs_of_the_old_one_alone(
        self, monkeypatch
    ):
        """They keep their slots, and one that waits still gets its turn."""
        _configure_limit(monkeypatch, "1")
        old = get_tool_semaphore()
        assert get_tool_semaphore() is old
        await old.acquire()
        waiting = asyncio.ensure_future(old.acquire())
        await asyncio.sleep(0)

        _configure_limit(monkeypatch, "2")
        assert await _slots_of_this_loop() == 2
        assert not waiting.done()

        old.release()
        assert await asyncio.wait_for(waiting, timeout=5.0)
        assert await _slots_of_this_loop() == 2


class TestTheSemaphoresOfSeveralLoops:
    """A loop's semaphore follows the limit by itself and goes with its loop."""

    @pytest.fixture
    def new_loop(self):
        """Make event loops that are closed at the end, if they are not already."""
        made: list[weakref.ref] = []

        def make() -> asyncio.AbstractEventLoop:
            loop = asyncio.new_event_loop()
            made.append(weakref.ref(loop))
            return loop

        yield make
        for ref in made:
            loop = ref()
            if loop is not None:
                loop.close()

    def test_a_changed_limit_reaches_every_loop(self, monkeypatch, new_loop):
        first, second = new_loop(), new_loop()
        _configure_limit(monkeypatch, "4")
        assert first.run_until_complete(_slots_of_this_loop()) == 4

        _configure_limit(monkeypatch, "1")
        assert second.run_until_complete(_slots_of_this_loop()) == 1
        assert first.run_until_complete(_slots_of_this_loop()) == 1
        # Of the same limit, and yet two: a semaphore serves one loop only.
        one, other = (
            loop.run_until_complete(_semaphore_of_this_loop())
            for loop in (first, second)
        )
        assert one is not other

    def test_a_new_loop_never_gets_the_semaphore_of_a_dead_one(
        self, monkeypatch, new_loop
    ):
        """Python can give a new object the id of a dead one."""
        other = new_loop()
        for _ in range(100):
            _configure_limit(monkeypatch, "4")
            dead = new_loop()
            dead.run_until_complete(_slots_of_this_loop())
            dead_id = id(dead)
            dead.close()
            del dead

            _configure_limit(monkeypatch, "1")
            other.run_until_complete(_slots_of_this_loop())
            loop = new_loop()
            assert loop.run_until_complete(_slots_of_this_loop()) == 1
            if id(loop) == dead_id:
                return
            loop.close()
        pytest.fail("no new loop had the id of a dead one, so nothing was tried")

    @pytest.mark.parametrize("waited", [False, True], ids=["no waiter", "a waiter"])
    def test_a_dead_loop_and_its_semaphore_are_collected(
        self, monkeypatch, new_loop, waited
    ):
        """A semaphore that ever had a waiter refers to its loop."""
        _configure_limit(monkeypatch, "1")

        async def use() -> weakref.ref:
            sem = get_tool_semaphore()
            await sem.acquire()
            if waited:
                waiting = asyncio.ensure_future(sem.acquire())
                await asyncio.sleep(0)
                sem.release()
                await waiting
            sem.release()
            return weakref.ref(sem)

        loop = new_loop()
        semaphore = loop.run_until_complete(use())
        loop.close()
        dead = weakref.ref(loop)
        del loop

        wait_until_collected(dead, semaphore)


# ---------------------------------------------------------------------------
# run_ivy_subprocess — success path
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestRunIvySubprocess:
    async def test_success(self):
        result = await run_ivy_subprocess(
            [sys.executable, "-c", "print('hello')"],
            timeout=10.0,
            use_semaphore=False,
        )
        assert result.success is True
        assert result.message == "OK"
        assert any("hello" in line for line in result.output_lines)
        assert result.duration > 0
        assert result.returncode == 0

    async def test_nonzero_exit(self):
        result = await run_ivy_subprocess(
            [sys.executable, "-c", "import sys; sys.exit(1)"],
            timeout=10.0,
            use_semaphore=False,
        )
        assert result.success is False
        assert "Exit code 1" in result.message
        assert result.returncode == 1

    async def test_stderr_combined(self):
        result = await run_ivy_subprocess(
            [
                sys.executable,
                "-c",
                "import sys; sys.stderr.write('err\\n'); print('out')",
            ],
            timeout=10.0,
            use_semaphore=False,
        )
        assert result.success is True
        lines = result.output_lines
        assert any("err" in line for line in lines)
        assert any("out" in line for line in lines)


# ---------------------------------------------------------------------------
# run_ivy_subprocess — error paths
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestRunIvySubprocessErrors:
    async def test_timeout(self):
        result = await run_ivy_subprocess(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            timeout=0.5,
            use_semaphore=False,
        )
        assert result.success is False
        assert "Timed out" in result.message

    async def test_timeout_keeps_output_written_before_the_kill(self):
        """A killed process must still surrender what it already emitted.

        ivy_check on an intractable model prints per-isolate progress and then
        stalls in the solver. Discarding that output leaves the caller unable to
        tell how far the run got or which isolate stalled -- the run reports
        nothing at all rather than a partial result.
        """
        result = await run_ivy_subprocess(
            [
                sys.executable,
                "-c",
                "import sys, time; print('isolate iso_a: PASS', flush=True); "
                "sys.stderr.write('progress\\n'); sys.stderr.flush(); time.sleep(30)",
            ],
            timeout=1.0,
            use_semaphore=False,
        )
        assert result.success is False
        assert "Timed out" in result.message
        joined = "\n".join(result.output_lines)
        assert "isolate iso_a: PASS" in joined, "stdout lost on timeout"
        assert "progress" in joined, "stderr lost on timeout"

    async def test_file_not_found(self):
        result = await run_ivy_subprocess(
            ["__nonexistent_ivy_tool__"],
            timeout=5.0,
            use_semaphore=False,
        )
        assert result.success is False
        assert "not found on PATH" in result.message

    async def test_cwd(self, tmp_path, monkeypatch):
        # A real child in tmp_path that inherits COV_CORE_* finds no
        # pyproject.toml there and writes statement coverage data, which
        # breaks the suite's coverage combine (Engine Landing 22, Slice A).
        for key in list(os.environ):
            if key.startswith(("COV_CORE_", "COVERAGE_")):
                monkeypatch.delenv(key)
        result = await run_ivy_subprocess(
            [sys.executable, "-c", "import os; print(os.getcwd())"],
            timeout=10.0,
            cwd=str(tmp_path),
            use_semaphore=False,
        )
        assert result.success is True
        assert str(tmp_path) in "\n".join(result.output_lines)


# ---------------------------------------------------------------------------
# The registry the shutdown sweep reads
# ---------------------------------------------------------------------------


def test_the_sweep_runs_inside_a_registration():
    """A signal handler interrupts the main thread wherever it is."""
    script = (
        "from ivy_lsp.infra.utils import async_subprocess as a\n"
        "class Interrupted(int):\n"
        "    def __hash__(self):\n"
        "        a.kill_all_registered()\n"
        "        return int.__hash__(self)\n"
        "a.register_pid(Interrupted(2**30), 'a run')\n"
        "print('done')\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", script], stdout=subprocess.PIPE, text=True, timeout=20
    )
    assert done.stdout == "done\n"


async def test_the_sweep_reaches_a_child_whose_leader_has_ended(stand_in):
    """As during the grace of a run whose child ignores SIGTERM."""
    command = stand_in(LEAVES_A_CHILD)
    proc = await _started(command)
    register_pid(proc.pid, "a run")
    proc.terminate()
    await proc.wait()
    assert len(await command.left(within=0.0)) == 1

    assert kill_all_registered() == 1
    assert await command.left() == []


async def test_the_sweep_lets_a_run_that_cleans_up_finish(stand_in):
    """It is asked to end, and the sweep is back before it has."""
    command = stand_in(TIDY)
    proc = await _started(command)
    register_pid(proc.pid, "a run", cleans_up=True)
    child = command.pids()[1]

    assert kill_all_registered() == 1
    assert not command.tidied
    assert await asyncio.wait_for(proc.wait(), 10.0) == 0
    assert command.tidied
    # What it has running at that moment is its own to end.
    assert await command.left(within=0.0) == [child]


async def test_the_sweep_leaves_a_clean_up_that_has_begun_alone(stand_in):
    """A second signal reaches the run, not the command its clean-up waits for."""
    command = stand_in(CLEANS_UP_WITH_A_COMMAND)
    proc = await start_or_terminate([str(command.path)], grace=5.0, cleans_up=True)
    await command.started()
    os.killpg(proc.pid, signal.SIGTERM)  # As a cancel of its call does.
    deadline = time.monotonic() + 15
    while not (command.path.parent / "cleaning").exists():
        assert time.monotonic() < deadline, "the clean-up never began"
        await asyncio.sleep(0.01)

    assert kill_all_registered() == 1
    assert await asyncio.wait_for(proc.wait(), 10.0) == 0
    assert command.tidied


async def test_the_sweep_kills_what_an_ended_run_with_a_clean_up_left(stand_in):
    command = stand_in(LEAVES_A_CHILD)
    proc = await _started(command)
    register_pid(proc.pid, "a run", cleans_up=True)
    proc.terminate()
    await proc.wait()

    assert kill_all_registered() == 1
    assert await command.left() == []


async def _in_start_or_terminate(command, grace: float) -> asyncio.Future:
    """Start *command* and return the start, which asyncio has not finished yet."""
    starting = asyncio.ensure_future(
        start_or_terminate([str(command.path)], grace=grace)
    )
    # One turn of the loop for the call, one for the start it waits for.
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    deadline = time.monotonic() + 15
    while not command.pids() and time.monotonic() < deadline:
        time.sleep(0.01)  # The event loop stands still meanwhile.
    assert command.pids(), "the command had not started"
    assert not starting.done()
    return starting


async def test_the_sweep_reaches_a_run_cancelled_while_it_starts(stand_in):
    """It has its whole grace, and a shutdown can come in that time."""
    command = stand_in(STUBBORN)
    starting = await _in_start_or_terminate(command, grace=600.0)
    starting.cancel()
    await asyncio.sleep(0.3)
    assert len(await command.left(within=0.0)) == 2

    assert kill_all_registered() == 1
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(starting, timeout=10.0)
    assert await command.left() == []


@contextlib.contextmanager
def _the_sweep_on_another_thread():
    """Start the sweep and give it time, while this thread's event loop stands still."""
    with ThreadPoolExecutor(max_workers=1) as pool:
        sweep = pool.submit(kill_all_registered)
        time.sleep(0.5)
        yield sweep


async def test_the_sweep_waits_for_a_start_on_another_thread(stand_in):
    command = stand_in(STUBBORN)
    with patch("ivy_lsp.infra.utils.async_subprocess.START_WAIT_SECS", 30.0):
        starting = await _in_start_or_terminate(command, grace=0.1)
        with _the_sweep_on_another_thread() as sweep:
            proc = await starting
            assert await asyncio.wrap_future(sweep) == 1
    await communicate_or_terminate(proc, timeout=5.0, grace=0.1)
    assert await command.left() == []


async def test_the_sweep_does_not_wait_for_a_start_that_never_finishes(stand_in):
    """A client that waits less than a second for its server would kill it."""
    assert START_WAIT_SECS <= 0.3
    command = stand_in(STUBBORN)
    starting = await _in_start_or_terminate(command, grace=0.1)
    with _the_sweep_on_another_thread() as sweep:
        assert sweep.result(timeout=20.0) == 0
    starting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await starting


async def test_the_sweep_never_waits_for_a_start_on_its_own_thread(stand_in):
    """The start cannot go on before the sweep is back."""
    command = stand_in(STUBBORN)
    starting = await _in_start_or_terminate(command, grace=0.1)
    with patch("ivy_lsp.infra.utils.async_subprocess.START_WAIT_SECS", 30.0):
        began = time.monotonic()
        assert starts_a_command_here()
        assert kill_all_registered() == 0
        assert time.monotonic() - began < 15.0
    starting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await starting
    assert not starts_a_command_here()


async def test_a_run_ended_while_it_starts_leaves_the_registry(stand_in):
    command = stand_in(STUBBORN)
    starting = await _in_start_or_terminate(command, grace=0.1)
    starting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(starting, timeout=10.0)

    with patch.object(os, "killpg") as killpg:
        kill_all_registered()
    killpg.assert_not_called()


async def test_a_run_that_ends_by_itself_leaves_the_registry():
    """Its process id can be another program's by the time of the shutdown."""
    module = "ivy_lsp.infra.utils.async_subprocess"
    with patch(f"{module}.register_pid", wraps=register_pid) as register:
        await run_ivy_subprocess([sys.executable, "-c", "pass"], timeout=20.0)
    register.assert_called_once()
    pid = register.call_args.args[0]

    with patch.object(os, "killpg") as killpg:
        kill_all_registered()
    assert pid not in [call.args[0] for call in killpg.call_args_list]


def test_a_worker_in_this_ones_group_is_ended_but_never_registered():
    """The sweep kills a registered process's group, which is the server's here."""
    worker = multiprocessing.get_context("spawn").Process(target=time.sleep, args=(60,))
    worker.start()
    try:
        with patch("ivy_lsp.infra.utils.async_subprocess.register_pid") as register:
            assert terminate_workers([worker], 5.0) == []
        assert not worker.is_alive()
        register.assert_not_called()
    finally:
        worker.kill()
        worker.join()


# ---------------------------------------------------------------------------
# terminate_tree
# ---------------------------------------------------------------------------


async def _started(command, **kwargs):
    """Start the stand-in *command* in its own session; wait until it runs."""
    kwargs.setdefault("start_new_session", True)
    proc = await asyncio.create_subprocess_exec(str(command.path), **kwargs)
    await command.started()
    return proc


class TestTerminateTree:
    """A process and what it started get SIGTERM, a grace, then SIGKILL."""

    async def test_a_tree_that_ignores_sigterm_is_killed_after_the_grace(
        self, stand_in
    ):
        command = stand_in(STUBBORN)
        proc = await _started(command)

        assert await terminate_tree(proc, 0.2) is True
        assert await command.left() == []
        assert proc.returncode == -signal.SIGKILL

    async def test_a_process_that_tidies_up_is_not_killed(self, stand_in):
        command = stand_in(TIDY)
        proc = await _started(command)

        assert await terminate_tree(proc, 10.0) is True
        assert command.tidied
        assert proc.returncode == 0
        assert await command.left() == []

    async def test_a_child_that_outlives_its_parent_is_killed_too(self, stand_in):
        command = stand_in(LEAVES_A_CHILD)
        proc = await _started(command)

        assert await terminate_tree(proc, 0.2) is True
        assert proc.returncode == -signal.SIGTERM
        assert await command.left() == []

    async def test_a_child_of_a_process_that_has_ended_is_reached(self, stand_in):
        command = stand_in(LEAVES_A_CHILD)
        proc = await _started(command)
        proc.terminate()
        await proc.wait()
        assert len(await command.left(within=0.0)) == 1

        assert await terminate_tree(proc, 0.2) is True
        assert await command.left() == []

    @pytest.mark.parametrize(
        ("states", "gone"),
        [("Z", True), ("ZX", True), ("ZS", False), ("", False)],
        ids=["ended", "all ended", "one runs", "not listed"],
    )
    async def test_a_group_whose_listed_processes_have_ended_is_gone(
        self, stand_in, tmp_path, monkeypatch, caplog, states, gone
    ):
        """Where signal 0 succeeds for a group of ended, uncollected processes.

        This test plays such a system: signal 0 always succeeds, and a folder
        stands in for the system's list of processes.
        """
        command = stand_in(LEAVES_A_CHILD)
        proc = await _started(command)
        rows = [("a (b) c", state, proc.pid) for state in states]
        rows.append((") Z 1 1", "S", 1))  # Of another group.
        listed = tmp_path / "proc"
        (listed / "self").mkdir(parents=True)
        for number, (name, state, group) in enumerate(rows, start=11):
            (listed / str(number)).mkdir()
            (listed / str(number) / "stat").write_text(
                f"{number} ({name}) {state} 1 {group} 1 0\n"
            )
        module = "ivy_lsp.infra.utils.async_subprocess"
        monkeypatch.setattr(f"{module}.PROCESS_LIST", str(listed))
        monkeypatch.setattr(f"{module}.KILL_WAIT_SECS", 0.2)
        killpg = os.killpg
        monkeypatch.setattr(os, "killpg", lambda g, s: killpg(g, s) if s else None)
        caplog.set_level(logging.WARNING)

        assert await terminate_tree(proc, 0.2) is gone
        assert len(caplog.records) == (0 if gone else 1)

    async def test_a_cancel_during_the_grace_kills_at_once(self, stand_in):
        command = stand_in(STUBBORN)
        proc = await _started(command)
        ending = asyncio.ensure_future(terminate_tree(proc, 600.0))
        await asyncio.sleep(0.1)
        ending.cancel()

        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(ending, timeout=10.0)
        assert await command.left() == []

    def test_a_process_in_this_ones_group_is_signalled_alone(self, stand_in):
        """The whole group would be the server itself, so it runs in a child."""
        command = stand_in(STUBBORN)
        script = (
            "import asyncio, sys\n"
            "from ivy_lsp.infra.utils.async_subprocess import terminate_tree\n"
            "async def main():\n"
            "    proc = await asyncio.create_subprocess_exec(\n"
            "        sys.argv[1], stdout=asyncio.subprocess.DEVNULL)\n"
            "    await asyncio.sleep(0.5)\n"
            "    print(await terminate_tree(proc, 0.2), proc.returncode)\n"
            "asyncio.run(main())\n"
        )
        server = subprocess.run(
            [sys.executable, "-c", script, str(command.path)],
            stdout=subprocess.PIPE,
            text=True,
            timeout=30,
            start_new_session=True,
        )
        assert (server.returncode, server.stdout) == (0, "True -9\n")

    async def test_a_process_that_will_not_go_is_named_in_a_warning(self, caplog):
        proc = MagicMock(pid=os.getpid(), returncode=None)
        caplog.set_level(logging.WARNING)
        with (
            patch("ivy_lsp.infra.utils.async_subprocess.KILL_WAIT_SECS", 0.05),
            patch.object(os, "getpgid", return_value=0),
        ):
            assert await terminate_tree(proc, 0.05) is False
        proc.terminate.assert_called_once_with()
        proc.kill.assert_called_once_with()
        assert [str(os.getpid()) in r.getMessage() for r in caplog.records] == [True]


class TestARunThatIsCutShort:
    """Past its timeout or on a cancel, a run leaves no process and no slot taken."""

    @pytest.fixture(autouse=True)
    def _one_slot(self, monkeypatch):
        monkeypatch.setenv("IVY_LSP_CANCEL_GRACE", "0.2")
        monkeypatch.setenv(_LIMIT_ENV, "1")
        reset_config()

    async def test_a_timeout_ends_the_tree_and_keeps_the_output(self, stand_in):
        command = stand_in("echo isolate iso_a\n" + STUBBORN)
        result = await run_ivy_subprocess([str(command.path)], timeout=1.0)

        assert "Timed out" in result.message
        assert result.output_lines == ["isolate iso_a"]
        assert await command.left() == []
        assert not get_tool_semaphore().locked()

    async def test_a_cancel_while_the_command_starts_ends_the_tree(self, stand_in):
        """The command runs before asyncio has set up its pipes."""
        command = stand_in(STUBBORN)
        run = asyncio.ensure_future(
            run_ivy_subprocess([str(command.path)], timeout=600.0)
        )
        # One turn of the loop for the run, one for the start it waits for.
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        deadline = time.monotonic() + 15
        while not command.pids() and time.monotonic() < deadline:
            time.sleep(0.01)  # The event loop stands still meanwhile.
        assert command.pids(), "the command had not started before the cancel"
        run.cancel()

        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(run, timeout=8.0)
        assert await command.left(within=0.0) == []
        assert not get_tool_semaphore().locked()

    async def test_a_cancel_ends_the_tree_and_frees_the_slot(self, stand_in):
        command = stand_in(STUBBORN)
        run = asyncio.ensure_future(
            run_ivy_subprocess([str(command.path)], timeout=600.0)
        )
        await command.started()
        assert get_tool_semaphore().locked()
        run.cancel()

        with pytest.raises(asyncio.CancelledError):
            await run
        assert await command.left(within=0.0) == []
        assert not get_tool_semaphore().locked()


# ---------------------------------------------------------------------------
# run_ivy_subprocess — display name
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestRunIvySubprocessDisplayName:
    """`-c` entry commands all begin with sys.executable; `name` tells them apart."""

    async def _spawn_phase_names(self, **kwargs) -> list[str]:
        timed = MagicMock(side_effect=lambda *a, **kw: contextlib.nullcontext())
        # Never spawn: a real child inherits COV_CORE_* and starts coverage.
        with (
            patch("ivy_lsp.infra.utils.async_subprocess.timed_phase", timed),
            patch(
                "asyncio.create_subprocess_exec",
                new=AsyncMock(side_effect=FileNotFoundError),
            ),
        ):
            result = await run_ivy_subprocess(
                [sys.executable, "-c", "pass"],
                timeout=5.0,
                use_semaphore=False,
                **kwargs,
            )
        # The FileNotFoundError message keeps cmd[0], never the display name.
        assert result.message == f"{sys.executable} not found on PATH"
        return [c.kwargs["name"] for c in timed.call_args_list]

    async def test_name_labels_the_spawn_phase(self):
        names = await self._spawn_phase_names(name="ivy_check")
        assert "spawn:ivy_check" in names

    async def test_without_name_the_spawn_phase_uses_cmd0(self):
        names = await self._spawn_phase_names()
        assert f"spawn:{sys.executable}" in names


# ---------------------------------------------------------------------------
# Semaphore concurrency limiting
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestSemaphoreLimiting:
    async def test_bounds_concurrency(self, monkeypatch):
        _configure_limit(monkeypatch, "2")

        script = (
            "import time; start = time.time(); time.sleep(0.3); "
            "print(start, time.time())"
        )
        runs = [
            run_ivy_subprocess(
                [sys.executable, "-c", script], timeout=10.0, use_semaphore=True
            )
            for _ in range(4)
        ]
        results = await asyncio.gather(*runs)

        assert all(r.success for r in results)
        spans = [tuple(map(float, r.output_lines[-1].split())) for r in results]
        at_once = [
            sum(start <= moment < end for start, end in spans) for moment, _ in spans
        ]
        assert max(at_once) <= 2, spans

    async def test_bypass_semaphore(self):
        result = await run_ivy_subprocess(
            [sys.executable, "-c", "print('fast')"],
            timeout=10.0,
            use_semaphore=False,
        )
        assert result.success is True
