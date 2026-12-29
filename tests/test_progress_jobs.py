"""The jobs in the progress registry.

A lazy builder registers its build as a ``job`` record under its name: ``queued``
while a gated build waits for the build lock, naming whom it waits behind, then
``running``, then ``done`` or ``failed`` (the builders' ``building`` and ``ready``
read ``running`` and ``done``). A build past its reporting deadline stays
``running`` with ``deadline_passed`` in ``extra``; one ``invalidate()`` superseded
ends ``done``, marked ``superseded``.

Only the Language Server's own compiler manager registers ``compile:<file>`` jobs:
a manager built with ``register_jobs=False`` registers none, and a compile made
inside a tool call shows as that call's ``detail``. The compile jobs themselves
are pinned in ``tests/test_compile_queue_manager.py``.

An ``index:all`` parent job holds its children's ids in ``extra["children"]``; its
registration is no engine code's, so only the record shape is pinned here.
"""

from __future__ import annotations

import asyncio
import threading
import time
from types import SimpleNamespace

import pytest

import ivy_lsp.infra.progress as progress_mod
import ivy_lsp.infra.utils.lazy_builder as lazy_builder_mod
import ivy_lsp.mcp.tools.assumptions as assumptions_mod
from ivy_lsp.core.compilation.compiler_manager import CompilerManager
from ivy_lsp.infra.progress import progress
from ivy_lsp.infra.utils.lazy_builder import LazyAsyncBuilder
from tests.helpers.assumptions_tool import (
    OSErrorManager,
    assumptions,
    state_and_context,
)
from tests.helpers.clocks import RegistryClock
from tests.helpers.compile_queue import ResultCollector, compile_queue, hold_in_start
from tests.helpers.lazy_builds import GatedBuild

pytestmark = pytest.mark.unit

_NAME = "probe"  # every builder here registers under this id
_WAIT = 5.0  # seconds: the bound on every wait in this file

# What a test holds and must let go of at teardown, even when it fails.
_HELD: list[threading.Event] = []
_GATES: list["_FakeGate"] = []


@pytest.fixture(autouse=True)
def _clean_registry_and_threads():
    """Start and end each test with an empty registry and no probe build running."""
    progress.clear()
    yield
    for event in _HELD:
        event.set()
    _HELD.clear()
    for gate in _GATES:
        gate.let_go()
    _GATES.clear()
    for thread in threading.enumerate():
        if thread.name in (f"{_NAME}-build", f"{_NAME}-deadline"):
            thread.join(10)
            assert not thread.is_alive(), f"{thread.name} did not exit"
    progress.clear()


class _FakeGate:
    """A build gate the test holds, as another build would, until it lets go.

    ``holder()`` names the test's label while it holds the gate; with
    ``named=False`` it reads nobody, as in the instant a holder releases.
    """

    def __init__(self, held_by: str, *, named: bool = True) -> None:
        self._lock = threading.Lock()
        self._label: str | None = None
        self._named = named
        self._test_holds = False
        self.acquire(held_by)
        self._test_holds = True
        _GATES.append(self)

    def acquire(self, holder: str) -> None:
        self._lock.acquire()
        self._label = holder

    def release(self) -> None:
        self._label = None
        self._lock.release()

    def holder(self) -> tuple[str, float] | None:
        label = self._label
        return (label, 0.0) if label is not None and self._named else None

    def let_go(self) -> None:
        """Release the gate the test holds; nothing when it already did."""
        if self._test_holds:
            self._test_holds = False
            self.release()


def _build(result=None, exc: Exception | None = None) -> GatedBuild:
    build = GatedBuild(result=result, exc=exc)
    _HELD.append(build.release)
    return build


def _builder(build, *, gate=None, budget: float | None = 30.0) -> LazyAsyncBuilder:
    return LazyAsyncBuilder(
        build, timeout=budget, retry_cooldown=0.0, name=_NAME, gate=gate
    )


def _start(builder: LazyAsyncBuilder) -> None:
    assert asyncio.run(builder.get_or_wait(0.0)) is None


def _job() -> dict:
    view = progress.get(_NAME)
    assert view is not None, "the build registered no job"
    return view


def _wait_phase(phase: str) -> dict:
    deadline = time.monotonic() + _WAIT
    while time.monotonic() < deadline:
        view = progress.get(_NAME)
        if view is not None and view["phase"] == phase:
            return view
        time.sleep(0.01)
    raise AssertionError(f"the job never read {phase!r}: {progress.get(_NAME)}")


# --- 1. a builder's job ------------------------------------------------------------


def test_a_gated_build_reads_queued_behind_the_holder_then_running_then_done(
    clock, monkeypatch
):
    # One clock, moved by hand, for the builder and the registry alike: the
    # readings below are exact, where a loaded machine would move a real one's.
    monkeypatch.setattr(
        lazy_builder_mod, "time", SimpleNamespace(monotonic=clock.monotonic)
    )
    gate = _FakeGate("requirement_graph")
    build = _build(result="value")
    builder = _builder(build, gate=gate)
    _start(builder)

    queued = _job()
    assert (queued["kind"], queued["name"], queued["phase"]) == ("job", _NAME, "queued")
    assert queued["detail"] == "behind requirement_graph, waited 0 s"
    assert queued["budget_s"] == 30.0
    # Its deadline clock has not started: no countdown while it waits.
    assert queued["budget_remaining_s"] is None
    clock.now += 1.1
    # Read live, counted from the request.
    assert _job()["detail"] == "behind requirement_graph, waited 1 s"

    gate.let_go()
    assert build.started.wait(_WAIT), "the build never started"
    running = _job()
    assert (running["phase"], running["detail"]) == ("running", None)
    # Counted from acquisition, as its deadline timer is; the wait is kept apart.
    assert running["extra"]["queued_s"] == 1.1
    assert running["elapsed_s"] == 0.0
    assert running["budget_remaining_s"] == 30.0

    build.release.set()
    done = _wait_phase("done")
    assert done["detail"] is None
    assert set(done["extra"]) == {"queued_s"}


def test_a_gated_build_with_no_named_holder_reads_waiting_for_the_build_lock():
    gate = _FakeGate("requirement_graph", named=False)
    builder = _builder(_build(result="value"), gate=gate)
    _start(builder)

    queued = _job()
    assert (queued["phase"], queued["detail"]) == (
        "queued",
        "waiting for the build lock",
    )


def test_a_build_with_no_gate_reads_running_from_the_start():
    build = _build(result="value")
    _start(_builder(build))

    view = _job()
    assert (view["phase"], view["detail"]) == ("running", None)
    # Its clock starts at the request, so its budget counts from begin.
    assert view["budget_remaining_s"] is not None
    assert view["extra"] == {}


def test_a_failing_build_ends_failed_with_its_error():
    build = _build(exc=RuntimeError("the model broke"))
    _start(_builder(build))
    build.release.set()

    failed = _wait_phase("failed")
    assert failed["detail"] == "the model broke"


def test_a_build_that_returns_none_ends_failed():
    build = _build(result=None)
    _start(_builder(build))
    build.release.set()

    assert _wait_phase("failed")["detail"] == "build returned None"


def test_a_build_past_its_deadline_stays_running_with_deadline_passed():
    build = _build(result="value")
    _start(_builder(build, budget=0.1))

    deadline = time.monotonic() + _WAIT
    while not _job()["extra"].get("deadline_passed"):
        assert time.monotonic() < deadline, f"no deadline_passed: {_job()}"
        time.sleep(0.01)
    late = _job()
    assert late["phase"] == "running"
    assert late["extra"]["deadline_passed"] is True

    build.release.set()
    assert _wait_phase("done")["extra"]["deadline_passed"] is True


def test_a_build_superseded_by_invalidate_ends_done_marked_superseded():
    build = _build(result="value")
    builder = _builder(build)
    _start(builder)
    assert build.started.wait(_WAIT), "the build never started"
    builder.invalidate()
    build.release.set()

    done = _wait_phase("done")
    assert done["extra"]["superseded"] is True
    assert done["detail"] == "superseded by invalidate(); its result was not stored"
    assert builder.value is None


class _BrokenGate:
    """A gate nobody holds, whose acquisition raises on the build's thread."""

    def acquire(self, holder: str) -> None:
        raise RuntimeError("the gate broke")

    def release(self) -> None:
        raise AssertionError("a gate never acquired was released")

    def holder(self) -> None:
        return None


def test_a_build_thread_that_ends_before_landing_ends_its_job_failed(monkeypatch):
    raised: list[BaseException] = []
    monkeypatch.setattr(
        threading, "excepthook", lambda args: raised.append(args.exc_value)
    )
    builder = _builder(_build(result="value"), gate=_BrokenGate())
    _start(builder)

    failed = _wait_phase("failed")
    assert failed["detail"] == "the build thread ended before the build landed"
    deadline = time.monotonic() + _WAIT
    while not raised and time.monotonic() < deadline:
        time.sleep(0.01)
    assert [str(exc) for exc in raised] == ["the gate broke"]


def test_a_builders_record_id_is_its_name():
    assert _builder(_build()).record_id == _NAME


# --- a registry call that raises strands no builder -----------------------------------


def _refused(*_args, **_kwargs):
    raise RuntimeError("the registry refused")


def test_a_begin_that_raises_leaves_the_builder_able_to_build(monkeypatch):
    """Never a builder that believes it is building forever, with no thread."""
    build = _build(result="value")
    builder = _builder(build)
    monkeypatch.setattr(progress, "begin", _refused)

    with pytest.raises(RuntimeError, match="the registry refused"):
        _start(builder)

    assert builder.get_status() == {"state": "not_built"}
    monkeypatch.undo()
    _start(builder)
    assert build.started.wait(_WAIT), "the builder never built again"
    build.release.set()
    assert _wait_phase("done")["detail"] is None


def test_a_failed_landing_whose_finish_raises_still_keeps_the_failure(monkeypatch):
    """The failure is the builder's state first, the record's after it."""
    raised: list[BaseException] = []
    monkeypatch.setattr(
        threading, "excepthook", lambda args: raised.append(args.exc_value)
    )
    build = _build(exc=ImportError("no ivy"))
    builder = LazyAsyncBuilder(
        build,
        timeout=30.0,
        retry_cooldown=0.0,
        name=_NAME,
        permanent_failure_check=lambda exc: isinstance(exc, ImportError),
    )
    finish = progress.finish

    def finish_but_the_landing(record_id, phase, **kwargs):
        if kwargs.get("detail") == "no ivy":
            _refused()
        return finish(record_id, phase, **kwargs)

    monkeypatch.setattr(progress, "finish", finish_but_the_landing)
    _start(builder)
    assert build.started.wait(_WAIT), "the build never started"
    build.release.set()
    deadline = time.monotonic() + _WAIT
    while not raised and time.monotonic() < deadline:
        time.sleep(0.01)

    assert [str(exc) for exc in raised] == ["the registry refused"]
    assert builder.get_status() == {
        "state": "failed",
        "error": "Permanent: no ivy",
        "permanent": True,
    }


# --- 6. a manager with jobs off registers none ----------------------------------------


def test_a_manager_built_with_jobs_off_registers_no_compile_job():
    got = ResultCollector()
    with compile_queue(
        timeout=10.0, max_concurrent=1, queue_timeout=5.0, register_jobs=False
    ) as (mgr, h):
        occupant = hold_in_start(mgr, h, got, "/w/hold.ivy")
        h.plan("/w/a.ivy", finish_after=0.0)
        mgr.compile_async("type a\n", "/w/a.ivy", got.callback("a"))
        # The queue still reports a position: a tool call's detail reads it.
        assert mgr.queue_position("/w/a.ivy") == 1
        occupant.finish()
        occupant.start_gate.set()
        assert got.one("a").success is True
        # A served cache hit registers nothing either.
        assert mgr.compile_sync("type a\n", "/w/a.ivy").success is True
        assert len(h.procs_for("/w/a.ivy")) == 1

    assert [v for v in progress.records() if v["id"].startswith("compile:")] == []


# --- 7. a compile inside a tool call is the call's detail -----------------------------


def _assumptions_call() -> dict | None:
    calls = [
        v
        for v in progress.records()
        if v["kind"] == "call" and v["name"] == "ivy_assumptions"
    ]
    assert len(calls) <= 1, calls
    return calls[0] if calls else None


async def _until_detail(text: str) -> None:
    deadline = time.monotonic() + _WAIT
    while True:
        view = _assumptions_call()
        if view is not None and view["detail"] == text:
            return
        assert time.monotonic() < deadline, f"the call never read {text!r}: {view}"
        await asyncio.sleep(0.01)


@pytest.fixture
def detail_calls(monkeypatch):
    """Every ``set_detail`` argument ``ivy_assumptions`` passes, in order."""
    seen: list = []
    real = assumptions_mod.set_detail

    def spy(text):
        seen.append(text)
        real(text)

    monkeypatch.setattr(assumptions_mod, "set_detail", spy)
    return seen


async def test_an_assumptions_compile_is_its_calls_detail_queued_then_compiling(
    tmp_path, detail_calls
):
    (tmp_path / "a.ivy").write_text("#lang ivy1.7\ntype t\n")
    got = ResultCollector()
    with compile_queue(
        timeout=10.0, max_concurrent=1, queue_timeout=10.0, register_jobs=False
    ) as (mgr, h):
        occupant = hold_in_start(mgr, h, got, "/w/hold.ivy")
        _, ctx = state_and_context(tmp_path)
        ctx.compiler_manager = mgr
        call = asyncio.ensure_future(assumptions(ctx, relative_path="a.ivy"))

        await _until_detail("compiling a.ivy, queue position 1")
        occupant.finish()
        occupant.start_gate.set()
        await _until_detail("compiling a.ivy")
        (ours,) = [p.channel for p in h.procs if p.channel.filepath != "/w/hold.ivy"]
        ours.finish()
        await asyncio.wait_for(call, _WAIT)

    assert len(detail_calls) == 2 and callable(detail_calls[0])
    assert detail_calls[1] is None
    assert _assumptions_call()["phase"] == "done"
    # A call keeps counting from its begin: no run clock, no queued_s.
    assert "queued_s" not in _assumptions_call()["extra"]
    assert [v for v in progress.records() if v["kind"] == "job"] == []


async def test_an_assumptions_compile_that_raises_still_clears_the_detail(
    tmp_path, detail_calls
):
    from ivy_lsp.mcp.server import create_mcp_app

    (tmp_path / "a.ivy").write_text("#lang ivy1.7\ntype t\n")
    _, ctx = state_and_context(tmp_path)
    ctx.compiler_manager = OSErrorManager()

    # The tool raises, so its reply is the internal-error text, not JSON.
    await create_mcp_app(ctx).call_tool("ivy_assumptions", {"relative_path": "a.ivy"})

    assert len(detail_calls) == 2 and callable(detail_calls[0])
    assert detail_calls[1] is None
    assert _assumptions_call()["phase"] == "failed"


# --- the run clock: a queued job's budget counts from its first run ------------------


@pytest.fixture
def clock(monkeypatch):
    """Drive the registry's monotonic clock by hand."""
    fake = RegistryClock()
    monkeypatch.setattr(progress_mod, "time", SimpleNamespace(monotonic=fake.monotonic))
    return fake


def test_a_run_clock_record_counts_from_its_first_run(clock):
    progress.begin(
        "job-1", "job", "compile", phase="queued", budget=10.0, run_clock=True
    )
    clock.now += 4.0
    queued = progress.get("job-1")
    assert (queued["elapsed_s"], queued["budget_remaining_s"]) == (4.0, None)
    assert queued["extra"] == {}

    progress.update("job-1", phase="running")
    clock.now += 3.0
    running = progress.get("job-1")
    assert running["extra"] == {"queued_s": 4.0}
    assert (running["elapsed_s"], running["budget_remaining_s"]) == (3.0, 7.0)

    # A return to queued keeps the stamped clock; a second run does not restamp it.
    progress.update("job-1", phase="queued")
    clock.now += 2.0
    requeued = progress.get("job-1")
    assert (requeued["elapsed_s"], requeued["budget_remaining_s"]) == (5.0, 5.0)
    progress.update("job-1", phase="running")
    clock.now += 1.0
    again = progress.get("job-1")
    assert (again["elapsed_s"], again["extra"]) == (6.0, {"queued_s": 4.0})

    progress.finish("job-1", "done")
    clock.now += 50.0
    done = progress.get("job-1")
    assert (done["elapsed_s"], done["budget_remaining_s"]) == (6.0, None)


def test_a_run_clock_record_that_never_ran_counts_from_begin(clock):
    progress.begin(
        "job-1", "job", "compile", phase="queued", budget=10.0, run_clock=True
    )
    clock.now += 2.5
    progress.finish("job-1", "cancelled")
    clock.now += 1.0

    view = progress.get("job-1")
    assert (view["elapsed_s"], view["budget_remaining_s"]) == (2.5, None)
    assert view["extra"] == {}


def test_a_run_clock_record_begun_running_stamps_its_clock_at_begin(clock):
    progress.begin("job-1", "job", "compile", budget=10.0, run_clock=True)
    clock.now += 3.0

    view = progress.get("job-1")
    assert (view["elapsed_s"], view["budget_remaining_s"]) == (3.0, 7.0)
    assert view["extra"] == {"queued_s": 0.0}


def test_a_record_without_the_run_clock_counts_from_begin_as_before(clock):
    progress.begin("call-1", "call", "ivy_verify", phase="queued", budget=10.0)
    clock.now += 4.0
    assert progress.get("call-1")["budget_remaining_s"] == 6.0

    progress.update("call-1", phase="running")
    clock.now += 3.0
    view = progress.get("call-1")
    assert (view["elapsed_s"], view["budget_remaining_s"]) == (7.0, 3.0)
    assert view["extra"] == {}


# --- 8. a parent job and its children: the record shape ------------------------------


def test_a_parent_job_holds_its_childrens_ids_and_counts_them():
    progress.begin(
        "index:all",
        "job",
        "index",
        detail="protocols 1 of 2 done",
        extra={"children": ["index:quic", "index:bgp"]},
    )
    progress.begin("index:quic", "job", "index", detail="files 120 of 645")
    progress.begin("index:bgp", "job", "index", phase="queued")

    views = {view["id"]: view for view in progress.records()}
    assert set(views) == {"index:all", "index:quic", "index:bgp"}
    parent = views["index:all"]
    assert parent["extra"]["children"] == ["index:quic", "index:bgp"]
    assert parent["detail"] == "protocols 1 of 2 done"
    assert views["index:quic"]["detail"] == "files 120 of 645"
    assert all(views[child]["kind"] == "job" for child in parent["extra"]["children"])


# --- 9. the per-submission record moved into the registry ----------------------------


def test_the_managers_submissions_list_is_gone():
    assert not hasattr(CompilerManager, "submissions")
