"""A compile that is cut short leaves no process, its own or one it started.

The compiles run in the manager's real child process. There Ivy's compiler is a
stand-in: importing it starts a command and waits for it, as a compile that runs a
program would. The command has a child of its own, and most ignore SIGTERM.
"""

from __future__ import annotations

import asyncio
import multiprocessing
import os
import signal
import subprocess
import sys
import threading
import time
from unittest.mock import patch

import pytest

from ivy_lsp.core.compilation.compiler_manager import CompilerManager
from ivy_lsp.infra.config import reset_config
from ivy_lsp.infra.utils.async_subprocess import (
    kill_all_registered,
    kill_multiprocessing_children,
)
from ivy_lsp.mcp.context import ToolContext
from ivy_lsp.mcp.tools.assumptions import register_assumption_tools
from tests.helpers.compile_queue import ResultCollector, compile_queue
from tests.helpers.mcp_helpers import CapturingMcp
from tests.helpers.reply import http_ctx
from tests.helpers.stand_in_runs import STUBBORN, TIDY

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("clean_child_env")]

WAIT = 60.0  # seconds: the bound on every wait for a real child
SOURCE = "#lang ivy1.7\ntype t\n"


@pytest.fixture(autouse=True)
def _short_grace(monkeypatch):
    monkeypatch.setenv("IVY_LSP_CANCEL_GRACE", "0.3")
    reset_config()


@pytest.fixture
def compiles_run(stand_in, tmp_path, monkeypatch):
    """Make a command that every compile of the test's workers runs."""
    # This process walks the includes with the real Ivy, loaded before the other.
    from ivy_lsp.core.compilation.compiler_manager import include_closure_digest

    assert include_closure_digest(SOURCE, str(tmp_path)) is not None
    ivy = tmp_path / "stand-in-ivy" / "ivy"
    ivy.mkdir(parents=True)
    (ivy / "__init__.py").touch()
    monkeypatch.syspath_prepend(str(ivy.parent))

    def make(body):
        one = stand_in(body)
        (ivy / "ivy_compiler.py").write_text(
            f"import subprocess\nsubprocess.run([{str(one.path)!r}])\n"
        )
        return one

    return make


@pytest.fixture
def command(compiles_run):
    """A command that ignores SIGTERM, which every compile runs."""
    return compiles_run(STUBBORN)


@pytest.fixture
def manager():
    """Make compiler managers, and shut them down after the test."""
    made = []

    def make(**options):
        made.append(CompilerManager(**options))
        return made[-1]

    yield make
    for mgr in made:
        mgr.shutdown()


@pytest.fixture
def file(tmp_path):
    path = tmp_path / "a.ivy"
    path.write_text(SOURCE)
    return str(path)


async def _nothing_runs(command, of=None) -> bool:
    """Whether the worker, the command it started and that one's child are gone."""
    return await command.left(of=of) == [] and multiprocessing.active_children() == []


async def _until(condition) -> None:
    deadline = time.monotonic() + 10
    while not condition():
        assert time.monotonic() < deadline, "it never came true"
        await asyncio.sleep(0.01)


async def test_a_timeout_ends_the_compile_and_what_it_started(command, manager, file):
    got = ResultCollector()
    manager(timeout=4.0).compile_async(SOURCE, file, got.callback("one"))
    await command.started()
    ((_, ir, _thread),) = await asyncio.to_thread(got.wait, "one", timeout=WAIT)

    assert ir.cause == "timed_out"
    assert list(ir.errors) == ["Compilation timed out after 4.0s"]
    assert await _nothing_runs(command)


async def test_a_shutdown_ends_the_compile_and_what_it_started(command, manager, file):
    got = ResultCollector()
    mgr = manager(timeout=WAIT)
    mgr.compile_async(SOURCE, file, got.callback("one"))
    await command.started()
    await asyncio.to_thread(mgr.shutdown)

    assert await _nothing_runs(command)
    ir = got.one("one")
    assert ir.marker == "cancelled"
    assert list(ir.errors) == [
        "Compilation cancelled by the compiler manager's shutdown"
    ]


async def test_a_compile_has_time_to_stop_by_itself(
    compiles_run, manager, file, monkeypatch
):
    monkeypatch.setenv("IVY_LSP_CANCEL_GRACE", "10")
    reset_config()
    command = compiles_run(TIDY)
    mgr = manager(timeout=WAIT)
    mgr.compile_async(SOURCE, file, lambda _ir: None)
    await command.started()
    await asyncio.to_thread(mgr.shutdown)

    assert command.tidied
    assert await _nothing_runs(command)


async def test_a_newer_compile_ends_the_older_and_what_it_started(
    command, manager, file
):
    got = ResultCollector()
    mgr = manager(timeout=WAIT)
    mgr.compile_async(SOURCE, file, got.callback("older"))
    older = await command.started()
    await asyncio.to_thread(mgr.compile_async, SOURCE, file, got.callback("newer"))

    assert await command.left(of=older) == []
    ir = got.one("older")
    assert ir.marker == "superseded"
    assert list(ir.errors) == ["Compilation superseded by a newer submission"]


async def test_the_exit_sweep_reaches_what_a_compile_started(command, manager, file):
    """A server that exits kills its workers without the manager's shutdown."""
    manager(timeout=WAIT).compile_async(SOURCE, file, lambda _ir: None)
    await command.started()

    assert kill_multiprocessing_children() == 1
    assert await _nothing_runs(command)


async def test_the_exit_sweep_reaches_what_an_ended_worker_left(
    command, manager, file, monkeypatch
):
    """The worker ends on SIGTERM, what it started has its grace, the server exits."""
    monkeypatch.setenv("IVY_LSP_CANCEL_GRACE", "10")
    reset_config()
    mgr = manager(timeout=WAIT)
    mgr.compile_async(SOURCE, file, lambda _ir: None)
    await command.started()
    shutdown = asyncio.ensure_future(asyncio.to_thread(mgr.shutdown))
    await _until(lambda: multiprocessing.active_children() == [])
    # Time for the ending to see that the worker is gone.
    await asyncio.sleep(0.3)
    assert len(await command.left(within=0.0)) == 2

    assert kill_all_registered() == 1
    assert await command.left() == []
    await shutdown


async def test_an_ended_compile_leaves_the_registry(command, manager, file):
    mgr = manager(timeout=WAIT)
    mgr.compile_async(SOURCE, file, lambda _ir: None)
    await command.started()
    await asyncio.to_thread(mgr.shutdown)

    with patch.object(os, "killpg") as killpg:
        kill_all_registered()
    killpg.assert_not_called()


async def test_a_compile_ends_with_a_server_that_is_killed(command, file):
    """The worker is in no group of the server's, so it watches the server itself."""
    script = (
        "import sys, time\n"
        "from ivy_lsp.core.compilation.compiler_manager import CompilerManager\n"
        "if __name__ == '__main__':\n"
        "    import ivy.ivy_utils\n"
        "    sys.path.insert(0, sys.argv[2])\n"
        "    source = open(sys.argv[1]).read()\n"
        "    CompilerManager(timeout=60).compile_async(source, sys.argv[1], print)\n"
        "    time.sleep(60)\n"
    )
    stand_in_ivy = sys.path[0]
    path = os.pathsep.join(p for p in sys.path if p != stand_in_ivy)
    server = subprocess.Popen(
        [sys.executable, "-c", script, file, stand_in_ivy],
        env={**os.environ, "PYTHONPATH": path},
        start_new_session=True,
    )
    try:
        running = await command.started()
        os.killpg(server.pid, signal.SIGKILL)
        server.wait()
        assert await command.left(within=10.0, of=running) == []
    finally:
        server.kill()
        server.wait()


# -- a cancelled ivy_assumptions call -----------------------------------------


@pytest.fixture
def audit(tmp_path, file):
    """Call ``ivy_assumptions`` on ``a.ivy``, compiling through a given manager."""

    def call(mgr, **arguments) -> asyncio.Future:
        ctx = ToolContext(root=str(tmp_path))
        ctx.compiler_manager = mgr
        app = CapturingMcp()
        register_assumption_tools(app, ctx)
        asked = {"relative_path": "a.ivy", "mcp_ctx": http_ctx(), **arguments}
        return asyncio.ensure_future(app.tools["ivy_assumptions"](**asked))

    return call


def _outcome(reply) -> tuple:
    said = reply.structuredContent["outcome"]
    return said["status"], said["reason"]


async def test_a_cancelled_audit_ends_its_compile_and_what_it_started(
    command, manager, audit
):
    call = audit(manager(timeout=WAIT))
    await command.started()
    call.cancel()

    reply = await call
    # The worker is gone when the call answers, not some time after.
    assert multiprocessing.active_children() == []
    assert _outcome(reply) == ("INCOMPLETE", "cancelled")
    assert await _nothing_runs(command)


async def test_an_audit_past_its_budget_ends_its_compile_and_what_it_started(
    command, manager, audit, monkeypatch
):
    monkeypatch.setenv("IVY_LSP_TOOL_TIMEOUT_IVY_ASSUMPTIONS", "4")
    reset_config()
    call = audit(manager(timeout=WAIT))
    await command.started()

    assert _outcome(await call) == ("INCOMPLETE", "timeout")
    assert await _nothing_runs(command)


async def test_a_cancelled_audit_leaves_the_other_audit_of_its_file_alone(audit, file):
    """It waits its turn, so the compile that runs is not its own."""
    with compile_queue(timeout=10.0) as (mgr, harness):
        first = audit(mgr)
        await _until(lambda: harness.procs_for(file))
        second = audit(mgr, mode="list")
        await asyncio.sleep(0.3)
        second.cancel()
        assert _outcome(await second) == ("INCOMPLETE", "cancelled")

        (process,) = harness.procs_for(file)
        assert not process.channel.killed
        process.channel.finish()
        assert (await first)["axioms"] == []


async def test_an_audit_cancelled_in_the_queue_does_not_wait_for_a_slot(
    audit, file, tmp_path
):
    other = tmp_path / "b.ivy"
    other.write_text(SOURCE)
    with compile_queue(timeout=10.0) as (mgr, harness):
        first = audit(mgr, relative_path="b.ivy")
        await _until(lambda: harness.procs_for(str(other)))
        second = audit(mgr)
        await _until(lambda: mgr.queue_position(file) == 1)
        cancelled = time.monotonic()
        second.cancel()
        assert _outcome(await second) == ("INCOMPLETE", "cancelled")
        assert time.monotonic() - cancelled < 2.0
        assert mgr.queue_position(file) is None

        (running,), (queued,) = harness.procs_for(str(other)), harness.procs_for(file)
        assert not running.channel.killed
        running.channel.finish()
        assert (await first)["axioms"] == []
    assert not queued.channel.started.is_set()


def test_a_callers_cancel_is_said_to_be_the_callers():
    """The shutdown's compiles carry the same marker with another reason."""
    with compile_queue(timeout=10.0) as (mgr, harness):
        # It answers true at the second look: the compile has started by then.
        looks = iter([False, True])
        ir = mgr.compile_sync("type t\n", "/w/a.ivy", lambda: next(looks))
        assert harness.procs_for("/w/a.ivy")[0].channel.killed
    assert ir.marker == "cancelled"
    assert list(ir.errors) == ["Compilation cancelled by its caller"]


def test_a_superseded_compile_that_its_caller_cancels_too_reads_superseded():
    """The first reason stays; here both come while the process is starting."""
    gate = threading.Event()
    with compile_queue(timeout=10.0) as (mgr, harness):

        def a_newer_one_comes_and_the_caller_leaves() -> bool:
            mgr.compile_async("type newer\n", "/w/a.ivy", lambda _ir: None)
            threading.Timer(0.3, gate.set).start()
            return True

        harness.plan("/w/a.ivy", start_gate=gate)
        ir = mgr.compile_sync(
            "type t\n", "/w/a.ivy", a_newer_one_comes_and_the_caller_leaves
        )
    assert ir.marker == "superseded"
    assert list(ir.errors) == ["Compilation superseded by a newer submission"]


def test_a_callers_cancel_leaves_the_newer_compile_of_its_file_registered():
    """The manager's shutdown still finds the newer one, and ends it."""
    got = ResultCollector()
    with compile_queue(timeout=10.0) as (mgr, harness):

        def a_newer_one_comes_and_the_caller_leaves() -> bool:
            mgr.compile_async("type newer\n", "/w/a.ivy", got.callback("newer"))
            return True

        older = mgr.compile_sync(
            "type t\n", "/w/a.ivy", a_newer_one_comes_and_the_caller_leaves
        )
        mgr.shutdown()
        assert older.marker == "superseded"
        assert got.one("newer").marker == "cancelled"
