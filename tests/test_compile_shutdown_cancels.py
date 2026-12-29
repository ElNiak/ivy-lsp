"""A compiler manager's shutdown withdraws its compiles (ivy-lsp Performance 23).

Performance 18's R1, R4 and R6: the shutdown marks every compile it holds
``cancelled`` before it kills any, so a running one reads ``cancelled`` and a
queued one never starts; a submission made after it is refused ``cancelled``
and starts no child; a bulk run counts such a result ``stale``; and a second
shutdown does nothing but say who called it.

A finalizer's shutdown gets a thread of its own, and an app's compiles are over when
the process has ended.

The compiles run in the manager's real spawn children, on a one-line source.
A shutdown made as soon as a compile reads ``running`` meets a child still
starting its interpreter, which cannot have sent a result yet.
"""

from __future__ import annotations

import asyncio
import itertools
import logging
import multiprocessing.context
import os
import sys
import threading
import time
import weakref
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from ivy_lsp.core.compilation import compiler_manager as cm
from ivy_lsp.core.compilation.compiler_manager import CompilerManager
from ivy_lsp.infra import progress as progress_module
from ivy_lsp.infra.config import reset_config
from ivy_lsp.infra.progress import progress
from tests.helpers.bulk_compile import (
    NotificationLog,
    assert_rendered,
    t3_summary_records,
)
from tests.helpers.child_run import run_in_a_child
from tests.helpers.compile_queue import (
    ResultCollector,
    compile_queue,
    join_waiters,
    on_disk,
    wait_started,
)
from tests.helpers.null_pipeline import null_pipeline
from tests.helpers.reentry import run_with_a_reentry
from tests.helpers.stand_in_runs import STUBBORN
from tests.helpers.started_threads import wait_until_collected

pytestmark = pytest.mark.unit

WAIT = 60.0  # seconds: the bound on every wait for a real child
SOURCE = "type cid\n"


def _source_file(tmp_path, name="a.ivy"):
    path = tmp_path / name
    path.write_text(SOURCE)
    return str(path)


def _phase(filepath):
    """Return the phase of *filepath*'s ``compile:<file>`` job, or None."""
    view = progress.get(f"compile:{filepath}")
    return None if view is None else view["phase"]


def _wait_state(filepath, state):
    """Return once *filepath*'s ``compile:<file>`` job reads *state*."""
    deadline = time.monotonic() + WAIT
    while time.monotonic() < deadline:
        if _phase(filepath) == state:
            return
        time.sleep(0.002)
    raise AssertionError(f"{filepath} never read {state!r}")


def _delivered(got, tag):
    """Return *tag*'s one delivery, waiting up to WAIT for a real child."""
    ((_, ir, _thread),) = got.wait(tag, timeout=WAIT)
    return ir


@contextmanager
def _records():
    """Collect the message of every ``log_phase`` record the manager writes."""
    messages = []
    real = cm.log_phase

    def spy(logger, **record):
        messages.append(record["message"])
        return real(logger, **record)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(cm, "log_phase", spy)
        yield messages


@contextmanager
def _counted_starts():
    """Yield the list of every spawn child the manager starts meanwhile."""
    starts = []
    real = multiprocessing.context.SpawnProcess.start

    def start(self):
        starts.append(self)
        return real(self)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(multiprocessing.context.SpawnProcess, "start", start)
        yield starts


@pytest.fixture
def manager():
    mgr = CompilerManager(staging_dir=None, timeout=WAIT)
    try:
        yield mgr
    finally:
        mgr.shutdown()
        join_waiters(WAIT)


def test_a_running_compile_is_delivered_cancelled_by_the_shutdown(tmp_path, manager):
    a = _source_file(tmp_path)
    got = ResultCollector()
    with _records() as messages:
        manager.compile_async(SOURCE, a, got.callback("a"))
        _wait_state(a, "running")
        manager.shutdown()
        ir = _delivered(got, "a")

    assert ir.success is False
    assert ir.marker == "cancelled"
    assert ir.cause is None
    assert ir.errors == ("Compilation cancelled by the compiler manager's shutdown",)
    assert _phase(a) == "cancelled"
    assert any(m.startswith("Compilation cancelled: staging=") for m in messages)
    assert not any(m.startswith("Compilation completed") for m in messages)


def test_a_queued_compile_is_delivered_cancelled_and_never_starts(tmp_path, manager):
    a, b = _source_file(tmp_path, "a.ivy"), _source_file(tmp_path, "b.ivy")
    got = ResultCollector()
    with _counted_starts() as starts, _records() as messages:
        manager.compile_async(SOURCE, a, got.callback("a"))
        _wait_state(a, "running")
        manager.compile_async(SOURCE, b, got.callback("b"))
        _wait_state(b, "queued")
        manager.shutdown()
        ir_a, ir_b = _delivered(got, "a"), _delivered(got, "b")

    assert ir_b.success is False
    assert ir_b.marker == "cancelled"
    assert ir_b.cause is None
    assert ir_b.errors == ("Compilation cancelled before it started",)
    # A's child only: B's never started, so no scratch file was written for it.
    assert len(starts) == 1
    assert ir_a.marker == "cancelled"
    assert (_phase(a), _phase(b)) == ("cancelled", "cancelled")
    assert sum(m.startswith("Compilation cancelled: staging=") for m in messages) == 2
    assert not any(m.startswith("Compilation completed") for m in messages)


def _collect_the_owner_while_a_compile_registers(folder):
    """The app that owns the manager is collected on the submitting thread."""

    class App:
        pass

    manager = CompilerManager(staging_dir=None, timeout=WAIT)
    apps, got = [App()], ResultCollector()
    weakref.finalize(apps[0], manager.shutdown)
    begin = progress.begin

    def collect_then_begin(*args, **kwargs):
        apps.clear()
        return begin(*args, **kwargs)

    a = _source_file(Path(folder))
    progress.begin = collect_then_begin
    with _counted_starts() as starts:
        manager.compile_async(SOURCE, a, got.callback("a"))
        ir = _delivered(got, "a")

    assert (ir.marker, _phase(a), starts) == ("cancelled", "cancelled", [])
    assert manager.get_stats()["activeProcesses"] == 0


def _submit_again(manager, got, filepath):
    """Compile a file whose kept result is too old to be served."""
    manager.compile_async(SOURCE, filepath, got.callback("again"))


def _ask_for_the_place(manager, _got, filepath):
    manager.queue_position(filepath)


def _shut_down_at_each_step_of_a_submission(folder):
    _shut_down_at_each_step(Path(folder), _submit_again)


def _shut_down_at_each_step_of_a_question(folder):
    _shut_down_at_each_step(Path(folder), _ask_for_the_place)


def _shut_down_at_each_step(folder, act):
    """A finalizer that shuts the manager down runs wherever Python collects."""
    a, b, c = (on_disk(folder, f"{name}.ivy", SOURCE) for name in "abc")
    for step in itertools.count():
        got = ResultCollector()
        with compile_queue(timeout=WAIT, cache_ttl=1e-9) as (mgr, h):
            mgr.compile_async(SOURCE, c, got.callback("first"))
            wait_started(h, c)
            h.procs_for(c)[-1].channel.finish()
            got.one("first")
            join_waiters(WAIT)
            for filepath in (a, b):
                mgr.compile_async(SOURCE, filepath, got.callback(filepath))
            wait_started(h, a)
            reached = run_with_a_reentry(
                lambda: act(mgr, got, b if act is _ask_for_the_place else c),
                mgr.shutdown,
                step,
                filename=cm.__file__,
            )
            if not reached:
                break
            for tag in (a, b, *(["again"] if act is _submit_again else [])):
                assert got.wait(tag)[0][1].marker == "cancelled"
            join_waiters(WAIT)
            assert mgr.get_stats()["activeProcesses"] == 0
            assert [p.channel.start_count for p in h.procs] == [1, 1] + [0] * (
                len(h.procs) - 2
            )
    assert step > 5


@pytest.mark.usefixtures("clean_child_env")
@pytest.mark.parametrize(
    "work",
    [
        _collect_the_owner_while_a_compile_registers,
        _shut_down_at_each_step_of_a_submission,
        _shut_down_at_each_step_of_a_question,
    ],
)
def test_a_shutdown_on_a_thread_that_holds_the_managers_lock_ends(tmp_path, work):
    """And it cancels every compile. A thread that waited for itself would not end."""
    run_in_a_child(work, str(tmp_path))


# -- the shutdown of a collected app, and of one alive at the exit --------------


def _app_that_nothing_serves(folder, **options):
    """Return the app ``start_mcp`` returns, and its manager, made with *options*."""
    from ivy_lsp.mcp import startup

    made = []

    def make(*args, **kwargs):
        made.append(CompilerManager(*args, **{**kwargs, **options}))
        return made[-1]

    with patch.object(cm, "CompilerManager", side_effect=make):
        app = startup.start_mcp(workspace_root=folder, _return_app=True)
    return app, made[0]


def _start_a_stubborn_compile(manager, folder, ivy):
    """Return the running processes of a compile that outlives a SIGTERM."""
    sys.path.insert(0, ivy)
    manager.compile_async(SOURCE, _source_file(Path(folder)), lambda _ir: None)
    pids = Path(ivy, "pids")
    deadline = time.monotonic() + WAIT
    while not pids.exists():
        assert time.monotonic() < deadline, "the compile never started its command"
        time.sleep(0.02)
    return [int(pid) for pid in pids.read_text().split()]


def _collect_the_app_then_exit(folder, ivy):
    app, manager = _app_that_nothing_serves(folder)
    pids = _start_a_stubborn_compile(manager, folder, ivy)
    collected = weakref.ref(app)
    del app
    wait_until_collected(collected)
    # Ends with an error when the collection waited until they were gone.
    for pid in pids:
        os.kill(pid, 0)


_KEPT_UNTIL_THE_EXIT = []


def _exit_with_the_app_alive(folder, ivy):
    app, manager = _app_that_nothing_serves(folder)
    _start_a_stubborn_compile(manager, folder, ivy)
    _KEPT_UNTIL_THE_EXIT.append(app)


def _exit_with_the_app_alive_and_an_older_finalizer(folder, ivy):
    # The test's own module, which Python imports before any other of the child.
    assert sys.modules["sitecustomize"].older_than_multiprocessing
    _exit_with_the_app_alive(folder, ivy)


@pytest.mark.usefixtures("clean_child_env")
@pytest.mark.parametrize(
    "work, grace",
    [
        # A long grace: the child looks at the processes before it is over.
        (_collect_the_app_then_exit, "5"),
        (_exit_with_the_app_alive, "1"),
        (_exit_with_the_app_alive_and_an_older_finalizer, "1"),
    ],
)
def test_the_exit_leaves_no_process_of_an_apps_compile(
    tmp_path, stand_in, monkeypatch, work, grace
):
    """An app's collection does not wait for its compiles to end; the exit does.

    It does so too in a process whose first finalizer is older than its import of
    ``multiprocessing``: ``weakref``'s exit callback then runs after the sweep of
    ``multiprocessing``'s children.
    """
    monkeypatch.setenv("IVY_LSP_CANCEL_GRACE", grace)
    if work is _exit_with_the_app_alive_and_an_older_finalizer:
        (tmp_path / "sitecustomize.py").write_text(
            "import sys, weakref\n"
            "weakref.finalize(weakref, int)\n"
            "older_than_multiprocessing = 'multiprocessing.util' not in sys.modules\n"
        )
        monkeypatch.syspath_prepend(str(tmp_path))
    # Closed streams: the child's error stream ends with the child.
    command = stand_in("exec >/dev/null 2>&1\n" + STUBBORN)
    package = command.path.parent / "ivy"
    package.mkdir()
    (package / "__init__.py").touch()
    (package / "ivy_compiler.py").write_text(
        f"import subprocess\nsubprocess.run([{str(command.path)!r}])\n"
    )
    folder = tmp_path / "workspace"
    folder.mkdir()
    run_in_a_child(work, str(folder), str(command.path.parent))

    assert command.pids()
    assert asyncio.run(command.left()) == []


def _collect_the_app_inside_a_registry_call(folder):
    """Another thread is in the manager's lock and waits for the registry's."""
    # The Language Server's manager lists its compiles in the registry but has no
    # finalizer, and ``start_mcp``'s is the reverse. This one has both.
    app, manager = _app_that_nothing_serves(folder, register_jobs=True)
    apps, collected = [app], weakref.ref(app)
    del app
    got, a = ResultCollector(), _source_file(Path(folder))
    in_the_registry, in_the_manager = threading.Event(), threading.Event()
    begin = progress.begin

    def begin_later(*args, **kwargs):
        in_the_manager.set()
        return begin(*args, **kwargs)

    def submit():
        assert in_the_registry.wait(WAIT)
        manager.compile_async(SOURCE, a, got.callback("a"))

    def collect_then_tell_the_time():
        if apps and threading.current_thread() is threading.main_thread():
            in_the_registry.set()
            assert in_the_manager.wait(WAIT)
            apps.clear()
            wait_until_collected(collected)
        return time.monotonic()

    submitter = threading.Thread(target=submit, daemon=True)
    submitter.start()
    clock = SimpleNamespace(monotonic=collect_then_tell_the_time)
    with (
        patch.object(progress, "begin", begin_later),
        patch.object(progress_module, "time", clock),
    ):
        progress.snapshot()
        submitter.join()
    assert _delivered(got, "a").marker == "cancelled"


def _collect_the_owner_at_each_step_of_a_thread(_folder):
    """The manager is shut down whichever lock of ``threading`` its thread holds."""

    def start_and_join():
        thread = threading.Thread(target=int, daemon=False)
        thread.start()
        thread.join()

    for step in itertools.count():
        manager = CompilerManager(staging_dir=None, timeout=WAIT)
        reached = run_with_a_reentry(
            start_and_join,
            manager.shutdown_from_finalizer,
            step,
            filename=threading.__file__,
        )
        if not reached:
            manager.shutdown()
            break
        deadline = time.monotonic() + WAIT
        while os.path.exists(manager._scratch_dir):
            assert time.monotonic() < deadline, f"never shut down at step {step}"
            time.sleep(0.002)
    assert step > 5


@pytest.mark.usefixtures("clean_child_env")
@pytest.mark.parametrize(
    "work",
    [
        _collect_the_app_inside_a_registry_call,
        _collect_the_owner_at_each_step_of_a_thread,
    ],
)
def test_a_finalizers_shutdown_waits_for_no_lock_of_its_thread(tmp_path, work):
    run_in_a_child(work, str(tmp_path))


def test_a_finalizer_shuts_down_itself_where_no_thread_starts(monkeypatch):
    def refuse(_thread):
        raise RuntimeError("can't start new thread")

    mgr = CompilerManager(staging_dir=None, timeout=WAIT)
    monkeypatch.setattr(threading.Thread, "start", refuse)
    mgr.shutdown_from_finalizer()

    assert not os.path.exists(mgr._scratch_dir)


def test_a_submission_after_the_shutdown_is_refused_and_starts_no_child(
    tmp_path, manager
):
    a = _source_file(tmp_path)
    got = ResultCollector()
    manager.shutdown()
    caller = threading.current_thread().name
    with _counted_starts() as starts, _records() as messages:
        manager.compile_async(SOURCE, a, got.callback("a"))
        ((_, ir, thread),) = got.wait("a", timeout=WAIT)
        late = manager.compile_sync(SOURCE, a)
        # Room for a second delivery, which must not come.
        time.sleep(0.2)

    assert ir.success is False
    assert ir.marker == "cancelled"
    assert ir.cause is None
    assert ir.errors == ("Compilation cancelled before it started",)
    assert starts == []
    assert len(got.of("a")) == 1
    # Off the caller's thread: a bulk run reads a callback on its own thread
    # as a cache hit.
    assert thread != caller and thread.startswith("ivy-compile-")
    assert late.marker == "cancelled"
    assert late.errors == ("Compilation cancelled before it started",)
    # Refused where it would register: it begins no job.
    assert progress.get(f"compile:{a}") is None
    assert sum(m.startswith("Compilation cancelled: staging=") for m in messages) == 2


def test_a_second_shutdown_only_names_its_caller(caplog):
    mgr = CompilerManager(staging_dir=None, timeout=WAIT)
    mgr.shutdown()
    assert not os.path.exists(mgr._scratch_dir)
    with caplog.at_level(logging.INFO, logger=cm.logger.name):
        mgr.shutdown()

    records = [r for r in caplog.records if r.name == cm.logger.name]
    # No "Could not remove scratch dir" WARNING: the second call removes nothing.
    assert [r.levelno for r in records] == [logging.INFO]
    assert records[0].getMessage() == (
        f"Compiler manager shutdown called again by {__name__}."
        "test_a_second_shutdown_only_names_its_caller; nothing to do"
    )


def _wait_running_and_queued(paths):
    """Return once one of *paths*' jobs reads ``running`` and one ``queued``."""
    deadline = time.monotonic() + WAIT
    while time.monotonic() < deadline:
        states = sorted(filter(None, (_phase(path) for path in paths)))
        if states == ["queued", "running"]:
            return
        time.sleep(0.002)
    raise AssertionError(f"never one running and one queued: {paths}")


@pytest.fixture
def window_of_two(monkeypatch):
    """A bulk run keeps at most two submissions outstanding."""
    monkeypatch.setenv("IVY_LSP_COMPILE_BULK_WINDOW", "2")
    reset_config()
    yield
    monkeypatch.delenv("IVY_LSP_COMPILE_BULK_WINDOW")
    reset_config()


class _HeldDeliveries:
    """The manager, with each result handed to the run only once released.

    The result still arrives on the manager's waiter thread, so the run never
    reads it as a cache hit.
    """

    def __init__(self, mgr):
        self._mgr = mgr
        self.release = threading.Event()

    def compile_async(self, source, filepath, callback):
        def held(ir):
            assert self.release.wait(WAIT), "the results were never released"
            callback(ir)

        self._mgr.compile_async(source, filepath, held)

    def __getattr__(self, name):
        return getattr(self._mgr, name)


@pytest.mark.usefixtures("window_of_two")
def test_a_bulk_run_cut_by_the_shutdown_counts_its_compiles_stale(tmp_path, manager):
    paths = [_source_file(tmp_path, f"t{i}.ivy") for i in range(3)]
    cancel = threading.Event()
    held = _HeldDeliveries(manager)
    pipeline = null_pipeline(held, NotificationLog())
    with t3_summary_records() as records:
        run = threading.Thread(
            target=pipeline.run_bulk_tier3,
            args=(paths,),
            kwargs={"cancel_event": cancel},
            daemon=True,
        )
        run.start()
        _wait_running_and_queued(paths)
        # As the server's shutdown does: the run's cancel, then the manager.
        cancel.set()
        manager.shutdown()
        # The results reach the run only after its submission has ended, so
        # the last one ends the run and its line reads "(stale final)"; a
        # result that beat the submission's end would leave the end to the
        # submission loop, whose line carries no marker.
        run.join(WAIT)
        assert not run.is_alive()
        held.release.set()
        deadline = time.monotonic() + WAIT
        while not records and time.monotonic() < deadline:
            time.sleep(0.01)

    (rec,) = records
    data = rec["data"]
    assert data["by_cause"] == {"stale": 2}
    assert data["cancelled"] is True
    assert data["stale_final"] is True
    assert (data["attempted"], data["total"], data["succeeded"]) == (2, 3, 0)
    assert rec["message"].startswith(
        "Bulk T3 compilation finished (stale final): 0 ok, 2 failed (stale 2) "
        "of 2 of 3 attempted (cache_hits 0) in "
    )
    assert_rendered(rec)


def test_a_real_result_read_after_the_shutdown_is_delivered_unmarked_and_uncached(
    tmp_path,
):
    # A real child cannot time this: the subprocess is faked, as in
    # test_compile_queue_manager.py. The child has exited (its kill fails)
    # and its real result is read only after the shutdown's mark.
    got = ResultCollector()
    with compile_queue() as (mgr, harness):
        a = on_disk(tmp_path, "a.ivy", "type t\n")
        harness.plan(a, kill_error=ProcessLookupError())
        mgr.compile_async("type t\n", a, got.callback("a"))
        wait_started(harness, a)
        mgr.shutdown()
        harness.procs_for(a)[0].channel.finish()
        ir = got.one("a")
        join_waiters()

        assert ir.success is True
        assert ir.marker is None
        assert mgr.get_stats()["cachedFiles"] == 0
        assert mgr.get_cached(a) is None
