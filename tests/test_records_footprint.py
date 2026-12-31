"""Every engine process records its footprint each minute and once as it ends.

A ``footprint`` row carries current and peak resident memory, CPU user and
system seconds, and the summed memory and count of the process's living descendants; the
exit path takes its sample before it kills the children; a normal return writes the exit
row too; without psutil the row says what it lacks and the server runs on.

On macOS a row also carries the physical footprint, its lifetime peak and the
descendants' sum; each test takes the expected value from its own
``proc_pid_rusage`` reading of the kernel. Where libproc is missing or cannot
read the process, the three fields are None and the row says why.
"""

from __future__ import annotations

import ctypes
import logging
import mmap
import multiprocessing
import os
import subprocess
import sys
import time

# Loaded here, before a test names another platform: psutil reads the platform as it is
# loaded, and a failed load leaves parts behind that spoil every later one.
import psutil
import pytest

import ivy_lsp.__main__ as entry
from ivy_lsp.infra.observability import (
    get_session_logger,
    reset_session_logger,
    reset_session_pin,
)
from ivy_lsp.infra.observability.footprint import (
    FootprintSampler,
    reset_footprint_sampler,
    start_footprint_sampler,
    write_exit_footprint,
)
from tests.helpers.entry_point import Exited, OsProxy, end_in_this_process
from tests.helpers.session_rows import (
    SESSION_ID,
    enable_session_rows,
    read_rows,
    rows_of,
)


@pytest.fixture(autouse=True)
def _fresh_sampler():
    yield
    reset_footprint_sampler()
    reset_session_logger()
    reset_session_pin()


@pytest.fixture
def child():
    """A living spawn child of this process, ended after the test."""
    process = multiprocessing.get_context("spawn").Process(
        target=time.sleep, args=(30,)
    )
    process.start()
    yield process
    if process.is_alive():
        process.kill()
    process.join(5)


MB = 1024 * 1024

macos = pytest.mark.skipif(
    sys.platform != "darwin",
    reason="the physical footprint is read from macOS's libproc",
)


class _KernelRusage(ctypes.Structure):
    """``struct rusage_info_v4`` as macOS's ``sys/resource.h`` declares it."""

    _fields_ = [("ri_uuid", ctypes.c_uint8 * 16)] + [
        (name, ctypes.c_uint64)
        for name in (
            "ri_user_time",
            "ri_system_time",
            "ri_pkg_idle_wkups",
            "ri_interrupt_wkups",
            "ri_pageins",
            "ri_wired_size",
            "ri_resident_size",
            "ri_phys_footprint",
            "ri_proc_start_abstime",
            "ri_proc_exit_abstime",
            "ri_child_user_time",
            "ri_child_system_time",
            "ri_child_pkg_idle_wkups",
            "ri_child_interrupt_wkups",
            "ri_child_pageins",
            "ri_child_elapsed_abstime",
            "ri_diskio_bytesread",
            "ri_diskio_byteswritten",
            "ri_cpu_time_qos_default",
            "ri_cpu_time_qos_maintenance",
            "ri_cpu_time_qos_background",
            "ri_cpu_time_qos_utility",
            "ri_cpu_time_qos_legacy",
            "ri_cpu_time_qos_user_initiated",
            "ri_cpu_time_qos_user_interactive",
            "ri_billed_system_time",
            "ri_serviced_system_time",
            "ri_logical_writes",
            "ri_lifetime_max_phys_footprint",
            "ri_instructions",
            "ri_cycles",
            "ri_billed_energy",
            "ri_serviced_energy",
            "ri_interval_max_phys_footprint",
            "ri_runnable_time",
        )
    ]


def kernel_reading(pid: int) -> _KernelRusage:
    """The kernel's own reading of *pid*, taken by the test, not by the engine."""
    info = _KernelRusage()
    libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
    assert libproc.proc_pid_rusage(pid, 4, ctypes.byref(info)) == 0
    return info


# A child that maps a file and reads every page (resident, but no part of its
# physical footprint) and dirties memory of its own (part of both), then waits.
_HOLD_MEMORY = """
import mmap, sys, time
blob = open(sys.argv[1], "rb")
mapped = mmap.mmap(blob.fileno(), 0, access=mmap.ACCESS_READ)
total = sum(mapped[offset] for offset in range(0, len(mapped), mmap.PAGESIZE))
own = bytearray(64 * 1024 * 1024)
for offset in range(0, len(own), mmap.PAGESIZE):
    own[offset] = 1
print("ready", flush=True)
time.sleep(60)
"""


@pytest.fixture
def holding_child(tmp_path):
    """A living child holding 64 MB of its own memory and 64 MB of a mapped file."""
    blob = tmp_path / "blob"
    blob.write_bytes(os.urandom(64 * MB))
    process = subprocess.Popen(
        [sys.executable, "-c", _HOLD_MEMORY, str(blob)],
        stdout=subprocess.PIPE,
        text=True,
    )
    assert process.stdout.readline().strip() == "ready"
    yield process
    process.kill()
    process.wait(5)


def test_a_footprint_row_carries_memory_cpu_and_the_living_descendants(
    monkeypatch, tmp_path, child
):
    events = enable_session_rows(monkeypatch, tmp_path)

    FootprintSampler(get_session_logger()).write("interval")

    (row,) = rows_of(read_rows(events), "footprint", "interval")
    payload = row["payload"]
    assert row["channel"] == "process"
    assert payload["rss_bytes"] > 1024 * 1024
    assert payload["peak_rss_bytes"] >= payload["rss_bytes"] * 0.5
    assert payload["cpu_user_s"] > 0
    assert payload["cpu_system_s"] >= 0
    assert payload["children"] >= 1
    assert payload["children_rss_bytes"] > 0


@macos
def test_a_footprint_row_records_the_physical_footprint_the_kernel_reports(
    monkeypatch, tmp_path
):
    events = enable_session_rows(monkeypatch, tmp_path)
    sampler = FootprintSampler(get_session_logger())

    before = kernel_reading(os.getpid()).ri_phys_footprint
    sampler.write("interval")
    after = kernel_reading(os.getpid()).ri_phys_footprint

    (row,) = rows_of(read_rows(events), "footprint", "interval")
    footprint = row["payload"]["phys_footprint_bytes"]
    assert min(before, after) - 2 * MB <= footprint <= max(before, after) + 2 * MB


@macos
def test_a_footprint_row_records_the_kernels_lifetime_peak_of_the_physical_footprint(
    monkeypatch, tmp_path
):
    events = enable_session_rows(monkeypatch, tmp_path)
    sampler = FootprintSampler(get_session_logger())
    region = mmap.mmap(-1, 256 * MB)
    for offset in range(0, len(region), mmap.PAGESIZE):
        region[offset] = 1
    region.close()

    before = kernel_reading(os.getpid()).ri_lifetime_max_phys_footprint
    sampler.write("interval")
    after = kernel_reading(os.getpid()).ri_lifetime_max_phys_footprint

    (row,) = rows_of(read_rows(events), "footprint", "interval")
    payload = row["payload"]
    assert before <= payload["peak_phys_footprint_bytes"] <= after
    assert payload["peak_phys_footprint_bytes"] >= (
        payload["phys_footprint_bytes"] + 200 * MB
    )


@macos
def test_a_footprint_row_sums_the_descendants_footprint_not_their_resident_size(
    monkeypatch, tmp_path, holding_child
):
    events = enable_session_rows(monkeypatch, tmp_path)
    sampler = FootprintSampler(get_session_logger())

    def kernel_sums() -> tuple[int, int, int]:
        readings = [
            kernel_reading(descendant.pid)
            for descendant in psutil.Process().children(recursive=True)
        ]
        return (
            sum(reading.ri_phys_footprint for reading in readings),
            sum(reading.ri_resident_size for reading in readings),
            len(readings),
        )

    before, resident, count = kernel_sums()
    sampler.write("interval")
    after, _, _ = kernel_sums()

    assert holding_child.poll() is None, "the child must live through the reading"
    assert abs(resident - before) > 8 * MB, "the two readings must differ to tell"
    (row,) = rows_of(read_rows(events), "footprint", "interval")
    total = row["payload"]["children_phys_footprint_bytes"]
    slack = 2 * MB * count
    assert min(before, after) - slack <= total <= max(before, after) + slack


class _RefusingLibproc:
    """A libproc whose every read fails, as for a process it may not read."""

    @staticmethod
    def proc_pid_rusage(pid, flavor, buffer):
        return -1


def _footprint_fields(payload: dict) -> list:
    return [
        payload["phys_footprint_bytes"],
        payload["peak_phys_footprint_bytes"],
        payload["children_phys_footprint_bytes"],
    ]


def _footprint_records(caplog) -> list:
    return [r for r in caplog.records if r.name.endswith("observability.footprint")]


@macos
def test_where_libproc_cannot_be_loaded_the_row_says_why_and_keeps_its_resident_fields(
    monkeypatch, tmp_path, caplog, child
):
    events = enable_session_rows(monkeypatch, tmp_path)

    def refuse(*args, **kwargs):
        raise OSError("no libproc in this image")

    monkeypatch.setattr(ctypes, "CDLL", refuse)
    with caplog.at_level(logging.DEBUG):
        FootprintSampler(get_session_logger()).write("interval")

    (row,) = rows_of(read_rows(events), "footprint", "interval")
    payload = row["payload"]
    assert _footprint_fields(payload) == [None, None, None]
    assert "no libproc in this image" in payload["phys_footprint_unavailable"]
    assert payload["rss_bytes"] > 0
    assert payload["children_rss_bytes"] > 0
    assert _footprint_records(caplog) == []


def test_on_a_platform_without_libproc_the_row_names_the_platform(
    monkeypatch, tmp_path
):
    events = enable_session_rows(monkeypatch, tmp_path)
    monkeypatch.setattr(sys, "platform", "linux")

    FootprintSampler(get_session_logger()).write("interval")

    (row,) = rows_of(read_rows(events), "footprint", "interval")
    payload = row["payload"]
    assert _footprint_fields(payload) == [None, None, None]
    assert "linux" in payload["phys_footprint_unavailable"]
    assert payload["peak_rss_bytes"] > 0


class _DescendantsEndedLibproc:
    """The real libproc for this process; every descendant reads as ended."""

    def __init__(self, real) -> None:
        self._real = real

    def proc_pid_rusage(self, pid, flavor, buffer):
        if pid != os.getpid():
            return -1
        return self._real.proc_pid_rusage(pid, flavor, buffer)


@macos
def test_a_descendant_that_ends_before_its_reading_is_left_out_of_the_sum(
    monkeypatch, tmp_path, child
):
    events = enable_session_rows(monkeypatch, tmp_path)
    real = ctypes.CDLL("/usr/lib/libproc.dylib")
    monkeypatch.setattr(
        ctypes, "CDLL", lambda *args, **kwargs: _DescendantsEndedLibproc(real)
    )

    FootprintSampler(get_session_logger()).write("interval")

    (row,) = rows_of(read_rows(events), "footprint", "interval")
    payload = row["payload"]
    assert payload["children"] >= 1
    assert payload["children_phys_footprint_bytes"] == 0
    assert payload["phys_footprint_bytes"] > MB


@macos
def test_when_the_process_cannot_be_read_the_row_says_why_and_nothing_raises(
    monkeypatch, tmp_path, caplog, child
):
    events = enable_session_rows(monkeypatch, tmp_path)
    monkeypatch.setattr(ctypes, "CDLL", lambda *args, **kwargs: _RefusingLibproc())
    with caplog.at_level(logging.DEBUG):
        FootprintSampler(get_session_logger()).write("interval")

    (row,) = rows_of(read_rows(events), "footprint", "interval")
    payload = row["payload"]
    assert _footprint_fields(payload) == [None, None, None]
    assert "could not read" in payload["phys_footprint_unavailable"]
    assert payload["rss_bytes"] > 0
    assert _footprint_records(caplog) == []


def test_the_sampler_writes_a_row_each_interval(monkeypatch, tmp_path):
    events = enable_session_rows(monkeypatch, tmp_path)

    sampler = FootprintSampler(get_session_logger(), interval_s=0.05).start()
    time.sleep(0.4)
    sampler.stop()

    assert len(rows_of(read_rows(events), "footprint", "interval")) >= 2


def _raise_exited(code: int) -> None:
    raise Exited(code)


def test_the_exit_path_takes_its_sample_before_it_kills_the_children(
    monkeypatch, tmp_path, child
):
    events = enable_session_rows(monkeypatch, tmp_path)
    start_footprint_sampler(get_session_logger(), interval_s=3600)
    # The test process has other children too (multiprocessing's resource
    # tracker): the exit row must count exactly what lived before the kill.
    alive = FootprintSampler(get_session_logger()).sample()["children"]
    monkeypatch.setattr(entry, "os", OsProxy(_exit=_raise_exited))
    monkeypatch.setattr(
        entry, "kill_all_registered", lambda: child.kill() or child.join(5)
    )
    monkeypatch.setattr(entry, "kill_multiprocessing_children", lambda: None)

    assert end_in_this_process() == 0

    (row,) = rows_of(read_rows(events), "footprint", "exit")
    assert not child.is_alive()
    assert alive >= 1
    assert row["payload"]["children"] == alive


@macos
def test_the_exit_row_reads_the_physical_footprint_without_loading_anything(
    monkeypatch, tmp_path
):
    events = enable_session_rows(monkeypatch, tmp_path)
    start_footprint_sampler(get_session_logger(), interval_s=3600)

    def refuse(*args, **kwargs):
        raise AssertionError("the exit path loaded a library")

    monkeypatch.setattr(ctypes, "CDLL", refuse)
    write_exit_footprint()

    (row,) = rows_of(read_rows(events), "footprint", "exit")
    payload = row["payload"]
    assert payload["phys_footprint_bytes"] > MB
    assert payload["peak_phys_footprint_bytes"] >= payload["phys_footprint_bytes"]
    assert "phys_footprint_unavailable" not in payload


def test_a_process_that_returns_normally_writes_its_exit_row(tmp_path):
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("CLAUDE_SESSION_ID", "CLAUDE_CODE_SESSION_ID")
    }
    env.update(
        IVY_SESSION_ID=SESSION_ID,
        IVY_OBSERVABILITY_ENABLED="1",
        IVY_OBSERVABILITY_DIR=str(tmp_path / "obs"),
    )
    script = (
        "from ivy_lsp.infra.observability import get_session_logger\n"
        "from ivy_lsp.infra.observability.footprint import start_footprint_sampler\n"
        "start_footprint_sampler(get_session_logger(), interval_s=3600)\n"
    )

    subprocess.run([sys.executable, "-c", script], env=env, check=True, timeout=60)

    events = tmp_path / "obs" / "sessions" / SESSION_ID / "events.jsonl"
    assert [r["name"] for r in rows_of(read_rows(events), "footprint")] == ["exit"]


def test_without_psutil_a_footprint_row_says_what_it_lacks_and_nothing_raises(
    monkeypatch, tmp_path, caplog
):
    events = enable_session_rows(monkeypatch, tmp_path)
    monkeypatch.setitem(sys.modules, "psutil", None)

    with caplog.at_level(logging.WARNING):
        sampler = FootprintSampler(get_session_logger())
    sampler.write("interval")

    (row,) = rows_of(read_rows(events), "footprint", "interval")
    payload = row["payload"]
    assert payload["rss_bytes"] is None
    assert payload["children"] is None
    assert payload["children_rss_bytes"] is None
    assert payload["children_phys_footprint_bytes"] is None
    assert "psutil" in payload["unavailable"]
    assert payload["peak_rss_bytes"] > 0
    if sys.platform == "darwin":
        # The process's own footprint is libproc's, not psutil's.
        assert payload["phys_footprint_bytes"] > MB
        assert payload["peak_phys_footprint_bytes"] > MB
    assert [r.levelno for r in caplog.records if "[FOOTPRINT]" in r.getMessage()] == [
        logging.WARNING
    ]
