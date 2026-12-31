"""``IVY_LSP_PROFILE`` starts a profiled run's tool in every engine process.

One environment-only variable naming yappi on
the wall or cpu clock, or memray with or without native traces; a server that
cannot start the tool refuses to start; the profile is written beside the
process's log before ``os._exit`` and at a normal end; a spawn child started by
a profiled server profiles itself under the server's log stem, and a yappi child
also saves on an interval, because the server SIGKILLs its children at exit.

yappi and memray are not installed in the engine's environment, so the
in-process tests replace them in ``sys.modules`` with fakes that record their
calls, and the child-process tests put a fake ``yappi.py`` first on
``PYTHONPATH``.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import ply.lex
import ply.yacc
import pytest

from ivy_lsp.infra.config import get_config, reset_config
from ivy_lsp.infra.observability import profile
from tests.helpers.entry_point import (
    Exited,
    OsProxy,
    end_in_this_process,
    read_or_unreadable,
    run_lsp_child,
)
from tests.helpers.mcp_child import ivy_lsp_root

pytestmark = pytest.mark.unit

# A fake yappi for the child-process tests: its stats' save writes the file.
_FAKE_YAPPI_PY = """\
def set_clock_type(clock):
    pass


def start(builtins=False, profile_threads=True):
    pass


def stop():
    pass


class _Stats:
    def save(self, path, type="ystat"):
        with open(path, "w") as out:
            out.write(type + " profile\\n")


def get_func_stats():
    return _Stats()
"""


def _run_python(tmp_path: Path, script: str, *args: str) -> subprocess.CompletedProcess:
    """Run *script* in a fresh interpreter whose ``yappi`` is the fake above.

    The environment is the test's, as ``run_lsp_child`` builds it, without the
    coverage hooks and the plugin options a live session would pass down.
    """
    fakes = tmp_path / "fakes"
    fakes.mkdir(exist_ok=True)
    (fakes / "yappi.py").write_text(_FAKE_YAPPI_PY)
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("COV_CORE_", "COVERAGE_", "CLAUDE_PLUGIN_OPTION_"))
    }
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (str(fakes), ivy_lsp_root(), env.get("PYTHONPATH")) if p
    )
    return subprocess.run(
        [sys.executable, "-c", script, *args],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )


_LOG_NAME = "ivy-lsp-2026-10-26T130000-42.log"
_STEM_NAME = "ivy-lsp-2026-10-26T130000-42"


class _FakeYappi(types.ModuleType):
    """Stands in for yappi: records each call; its stats' ``save`` writes the file."""

    def __init__(self, calls: list) -> None:
        super().__init__("yappi")
        self.calls = calls

    def set_clock_type(self, clock: str) -> None:
        self.calls.append(("set_clock_type", clock))

    def start(self, builtins: bool = False, profile_threads: bool = True) -> None:
        self.calls.append(("start", builtins, profile_threads))

    def stop(self) -> None:
        self.calls.append(("stop",))

    def get_func_stats(self) -> "_FakeStats":
        return _FakeStats(self.calls)


class _FakeStats:
    def __init__(self, calls: list) -> None:
        self.calls = calls

    def save(self, path: str, type: str = "ystat") -> None:
        self.calls.append(("save", path, type))
        Path(path).write_text(f"{type} profile\n")


class _FakeMemray(types.ModuleType):
    """Stands in for memray: its ``Tracker`` records each call and writes the file."""

    def __init__(self, calls: list) -> None:
        super().__init__("memray")

        class Tracker:
            def __init__(self, file_name: str, *, native_traces: bool = False) -> None:
                calls.append(("Tracker", file_name, native_traces))
                self.file_name = file_name

            def __enter__(self) -> "Tracker":
                calls.append(("enter",))
                Path(self.file_name).write_bytes(b"memray capture\n")
                return self

            def __exit__(self, *exc_info: object) -> bool:
                calls.append(("exit",))
                return False

        self.Tracker = Tracker


@pytest.fixture(autouse=True)
def _plys_null_loggers_put_back():
    """Put ply's two NullLogger classes back as each test found them.

    A yappi start patches them in place, process-wide; this file's tests start yappi.
    """
    saved = [
        (
            cls,
            {
                name: cls.__dict__.get(name)
                for name in ("__getattribute__", "__getattr__")
            },
        )
        for cls in (ply.lex.NullLogger, ply.yacc.NullLogger)
    ]
    yield
    for cls, attrs in saved:
        for name, value in attrs.items():
            if value is None and name in cls.__dict__:
                delattr(cls, name)
            elif value is not None and cls.__dict__.get(name) is not value:
                setattr(cls, name, value)


@pytest.fixture
def yappi_calls(monkeypatch) -> list:
    """The calls a fake yappi, installed in ``sys.modules``, receives."""
    calls: list = []
    monkeypatch.setitem(sys.modules, "yappi", _FakeYappi(calls))
    return calls


@pytest.fixture
def memray_calls(monkeypatch) -> list:
    """The calls a fake memray, installed in ``sys.modules``, receives."""
    calls: list = []
    monkeypatch.setitem(sys.modules, "memray", _FakeMemray(calls))
    return calls


class TestTheKey:
    def test_the_variable_reaches_the_config(self, monkeypatch):
        monkeypatch.setenv("IVY_LSP_PROFILE", "memray")
        reset_config()

        assert get_config().profile == "memray"

    def test_unset_means_off(self, monkeypatch):
        monkeypatch.delenv("IVY_LSP_PROFILE", raising=False)
        reset_config()

        assert get_config().profile is None


class TestServerStart:
    def test_yappi_starts_on_the_wall_clock_over_every_thread(
        self, yappi_calls, tmp_path
    ):
        path = profile.start_server_profile("yappi", str(tmp_path / _LOG_NAME))

        assert path == str(tmp_path / f"{_STEM_NAME}.yappi-wall.pstat")
        assert yappi_calls == [("set_clock_type", "wall"), ("start", False, True)]

    def test_the_save_stops_yappi_then_writes_the_pstat_through_a_temporary_file(
        self, yappi_calls, tmp_path
    ):
        path = profile.start_server_profile("yappi", str(tmp_path / _LOG_NAME))

        profile.save_active()

        stop, (save, written, kind) = yappi_calls[2:]
        assert stop == ("stop",)
        assert (save, kind) == ("save", "pstat")
        assert written != path
        assert Path(path).read_text() == "pstat profile\n"
        assert sorted(p.name for p in tmp_path.iterdir()) == [
            f"{_STEM_NAME}.yappi-wall.pstat"
        ]

    def test_yappi_cpu_starts_on_the_cpu_clock(self, yappi_calls, tmp_path):
        path = profile.start_server_profile("yappi-cpu", str(tmp_path / _LOG_NAME))

        assert path == str(tmp_path / f"{_STEM_NAME}.yappi-cpu.pstat")
        assert yappi_calls == [("set_clock_type", "cpu"), ("start", False, True)]

    @pytest.mark.parametrize(
        "value, native", [("memray", False), ("memray-native", True)]
    )
    def test_memray_enters_a_tracker_and_the_save_leaves_it(
        self, memray_calls, tmp_path, value, native
    ):
        path = profile.start_server_profile(value, str(tmp_path / _LOG_NAME))

        assert path == str(tmp_path / f"{_STEM_NAME}.memray.bin")
        assert memray_calls == [("Tracker", path, native), ("enter",)]
        profile.save_active()
        assert memray_calls[2:] == [("exit",)]

    def test_a_value_is_read_stripped_and_in_any_case(self, yappi_calls, tmp_path):
        path = profile.start_server_profile(" YAPPI-CPU ", str(tmp_path / _LOG_NAME))

        assert path == str(tmp_path / f"{_STEM_NAME}.yappi-cpu.pstat")

    @pytest.mark.parametrize("value", [None, "", "  "])
    def test_a_blank_value_is_off_and_imports_nothing(
        self, monkeypatch, tmp_path, value
    ):
        # An absent tool would raise if anything tried to import it.
        monkeypatch.setitem(sys.modules, "yappi", None)
        monkeypatch.setitem(sys.modules, "memray", None)

        assert profile.start_server_profile(value, str(tmp_path / _LOG_NAME)) is None
        profile.save_active()


class _YappiThatCannotStart(_FakeYappi):
    def start(self, builtins: bool = False, profile_threads: bool = True) -> None:
        raise RuntimeError("profiler already running")


class TestRefusal:
    """A server that cannot run the tool its variable names refuses to start."""

    def test_an_unknown_value_is_refused_naming_it_and_the_known_values(self, tmp_path):
        with pytest.raises(profile.ProfileRefused) as refused:
            profile.start_server_profile("bogus", str(tmp_path / _LOG_NAME))

        message = str(refused.value)
        assert message.startswith("IVY_LSP_PROFILE='bogus' is not a profile")
        assert "(yappi, yappi-cpu, memray, memray-native)" in message

    @pytest.mark.parametrize(
        "value, module",
        [
            ("yappi", "yappi"),
            ("yappi-cpu", "yappi"),
            ("memray", "memray"),
            ("memray-native", "memray"),
        ],
    )
    def test_a_tool_that_cannot_be_imported_is_refused_naming_it(
        self, monkeypatch, tmp_path, value, module
    ):
        monkeypatch.setitem(sys.modules, module, None)

        with pytest.raises(profile.ProfileRefused) as refused:
            profile.start_server_profile(value, str(tmp_path / _LOG_NAME))

        assert f"names {module}, which this server cannot import" in str(refused.value)
        assert list(tmp_path.iterdir()) == []

    def test_a_tool_whose_start_raises_is_refused(self, monkeypatch, tmp_path):
        calls: list = []
        monkeypatch.setitem(sys.modules, "yappi", _YappiThatCannotStart(calls))

        with pytest.raises(profile.ProfileRefused) as refused:
            profile.start_server_profile("yappi", str(tmp_path / _LOG_NAME))

        assert "yappi could not start (RuntimeError: profiler already running)" in str(
            refused.value
        )

    def test_a_refused_start_leaves_nothing_to_save(self, monkeypatch, tmp_path):
        calls: list = []
        monkeypatch.setitem(sys.modules, "yappi", _YappiThatCannotStart(calls))
        with pytest.raises(profile.ProfileRefused):
            profile.start_server_profile("yappi", str(tmp_path / _LOG_NAME))

        profile.save_active()

        assert calls == [("set_clock_type", "wall")]
        assert list(tmp_path.iterdir()) == []


class TestHandDownAndNormalEnd:
    def test_a_start_hands_the_stem_and_the_value_down_to_spawn_children(
        self, yappi_calls, tmp_path
    ):
        profile.start_server_profile(" Yappi-CPU", str(tmp_path / _LOG_NAME))

        assert os.environ[profile.STEM_ENV] == str(tmp_path / _STEM_NAME)
        assert os.environ[profile.PROFILE_ENV] == "yappi-cpu"

    def test_a_process_that_returns_normally_leaves_its_profile(self, tmp_path):
        """The MCP process's normal return, which no cleanup follows."""
        log = tmp_path / _LOG_NAME
        script = (
            "import sys\n"
            "from ivy_lsp.infra.observability import profile\n"
            "profile.start_server_profile('yappi', sys.argv[1])\n"
        )

        done = _run_python(tmp_path, script, str(log))

        assert done.returncode == 0, done.stderr
        saved = tmp_path / f"{_STEM_NAME}.yappi-wall.pstat"
        assert saved.read_text() == "pstat profile\n"


class _StatsThatCannotSave(_FakeStats):
    def save(self, path: str, type: str = "ystat") -> None:
        raise OSError(28, "No space left on device")


class _YappiThatCannotSave(_FakeYappi):
    def get_func_stats(self) -> _FakeStats:
        return _StatsThatCannotSave(self.calls)


class TestTheSave:
    def test_the_save_runs_once(self, yappi_calls, tmp_path):
        profile.start_server_profile("yappi", str(tmp_path / _LOG_NAME))

        profile.save_active()
        profile.save_active()

        assert [call[0] for call in yappi_calls].count("save") == 1

    def test_a_failing_save_raises_nothing_and_says_so_on_fd_2(
        self, monkeypatch, capfd, tmp_path
    ):
        calls: list = []
        monkeypatch.setitem(sys.modules, "yappi", _YappiThatCannotSave(calls))
        path = profile.start_server_profile("yappi", str(tmp_path / _LOG_NAME))

        profile.save_active()

        assert capfd.readouterr().err == (
            f"[PROFILE] The profile {path} was not saved: OSError: "
            "[Errno 28] No space left on device\n"
        )


class TestTheProfileIsItsOwnersAlone:
    """A profile in the temporary folder must not be readable by other users."""

    @pytest.fixture(autouse=True)
    def _files_are_readable_by_all_unless_closed(self):
        before = os.umask(0o022)
        yield
        os.umask(before)

    @pytest.mark.parametrize("value", ["yappi", "yappi-cpu", "memray", "memray-native"])
    def test_a_servers_profile(self, yappi_calls, memray_calls, tmp_path, value):
        path = profile.start_server_profile(value, str(tmp_path / _LOG_NAME))
        profile.save_active()
        assert Path(path).stat().st_mode & 0o777 == 0o600

    @pytest.mark.parametrize("value", ["yappi", "memray"])
    def test_a_childs_profile(
        self, yappi_calls, memray_calls, monkeypatch, tmp_path, value
    ):
        monkeypatch.setenv("IVY_LSP_PROFILE", value)
        monkeypatch.setenv("IVY_LSP_PROFILE_STEM", str(tmp_path / _STEM_NAME))
        path = profile.start_child_profile()
        profile.save_active()
        assert Path(path).stat().st_mode & 0o777 == 0o600

    def test_a_capture_that_is_still_being_written(self, memray_calls, tmp_path):
        path = profile.start_server_profile("memray", str(tmp_path / _LOG_NAME))
        assert Path(path).stat().st_mode & 0o777 == 0o600


class TestTheExitPath:
    """The clean end's way out, which the signal handler and the watchdog share."""

    @staticmethod
    def _entry_whose_exit_records(monkeypatch, saved: Path, exits: list):
        """``ivy_lsp.__main__`` with its killers stubbed and ``os._exit`` recording.

        The stub records the exit code and whether the profile was on disk.
        """
        import ivy_lsp.__main__ as entry

        def _exit(code: int) -> None:
            exits.append((code, saved.exists()))
            raise Exited(code)

        monkeypatch.setattr(entry, "kill_all_registered", lambda: None)
        monkeypatch.setattr(entry, "kill_multiprocessing_children", lambda: None)
        monkeypatch.setattr(entry, "os", OsProxy(_exit=_exit))
        return entry

    def test_the_profile_is_on_disk_when_os_exit_runs(
        self, yappi_calls, monkeypatch, tmp_path
    ):
        saved = Path(profile.start_server_profile("yappi", str(tmp_path / _LOG_NAME)))
        exits: list = []
        self._entry_whose_exit_records(monkeypatch, saved, exits)

        end_in_this_process()

        assert exits == [(0, True)]

    def test_an_action_that_raises_still_saves_then_exits(
        self, yappi_calls, monkeypatch, tmp_path
    ):
        saved = Path(profile.start_server_profile("yappi", str(tmp_path / _LOG_NAME)))
        exits: list = []
        self._entry_whose_exit_records(monkeypatch, saved, exits)

        def _raising_action() -> None:
            raise RuntimeError("cleanup failed")

        end_in_this_process([_raising_action])

        assert exits == [(0, True)]

    def test_a_save_that_raises_still_exits(self, monkeypatch, tmp_path):
        exits: list = []
        entry = self._entry_whose_exit_records(monkeypatch, tmp_path / "none", exits)

        def _raising_save() -> None:
            raise RuntimeError("save broke its contract")

        monkeypatch.setattr(entry, "save_active", _raising_save)

        end_in_this_process()

        assert exits == [(0, False)]


_YAPPI_THAT_CANNOT_IMPORT_PY = (
    'raise ImportError("yappi is not built for this interpreter")\n'
)

# A signal lands inside the final save. The sleep gives the handler its turn.
_YAPPI_SIGNALLED_AT_ITS_END_PY = (
    _FAKE_YAPPI_PY
    + """

def stop():
    import os, signal, time

    os.kill(os.getpid(), signal.SIGTERM)
    time.sleep(5)
"""
)

# The same, one step earlier: while the save stops the thread of the interval saves.
_YAPPI_SIGNALLED_AS_THE_SAVER_STOPS_PY = (
    _FAKE_YAPPI_PY
    + """
import os, signal, sys, threading, time

_notify_all = threading.Condition.notify_all


def _signalled(self):
    if sys._getframe(2).f_code.co_name == "finish":
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(0.2)
    _notify_all(self)


threading.Condition.notify_all = _signalled
"""
)


def _run_language_server(
    tmp_path: Path, value: str, yappi_py: str = _FAKE_YAPPI_PY
) -> tuple[subprocess.CompletedProcess, Path]:
    """Run ``python -m ivy_lsp --lsp-only`` to the end of its input.

    Stdin is closed, so a server that starts ends at once by its clean end.
    No sidecar starts, and the runtime folder is the test's own, so no port or
    slot file reaches a live session's. The environment is ``run_lsp_child``'s.

    Returns:
        The finished process and the path of its log.
    """
    fakes = tmp_path / "fakes"
    fakes.mkdir()
    (fakes / "yappi.py").write_text(yappi_py)
    workspace = tmp_path / "ws"
    workspace.mkdir()
    log = tmp_path / _LOG_NAME
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("COV_CORE_", "COVERAGE_", "CLAUDE_PLUGIN_OPTION_"))
    }
    env.update(
        {
            "IVY_LSP_PROFILE": value,
            "IVY_LSP_LOG_FILE": str(log),
            "IVY_LSP_LOG_LEVEL": "INFO",
            "IVY_LSP_RUNTIME_DIR": str(tmp_path / "runtime"),
            "IVY_OBSERVABILITY_DIR": str(tmp_path / "obs"),
            "IVY_WORKSPACE_ROOT": str(workspace),
            "IVY_SESSION_ID": f"p13-test-{os.getpid()}-{tmp_path.name}",
            "PYTHONPATH": os.pathsep.join(
                p for p in (str(fakes), ivy_lsp_root(), env.get("PYTHONPATH")) if p
            ),
        }
    )
    done = subprocess.run(
        [sys.executable, "-m", "ivy_lsp", "--lsp-only"],
        cwd=str(tmp_path),
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=120,
    )
    return done, log


class TestTheServer:
    def test_an_unknown_value_stops_the_server_at_its_start(self, tmp_path):
        done, log = _run_language_server(tmp_path, "bogus")

        assert done.returncode == 1, done.stderr
        assert (
            "[PROFILE] IVY_LSP_PROFILE='bogus' is not a profile this server knows "
            "(yappi, yappi-cpu, memray, memray-native). Unset it, or set one of "
            "those. The server does not start."
        ) in log.read_text()

    def test_a_tool_it_cannot_import_stops_the_server_at_its_start(self, tmp_path):
        done, log = _run_language_server(
            tmp_path, "yappi", yappi_py=_YAPPI_THAT_CANNOT_IMPORT_PY
        )

        assert done.returncode == 1, done.stderr
        text = log.read_text()
        assert "[PROFILE] IVY_LSP_PROFILE='yappi' names yappi" in text
        assert "yappi is not built for this interpreter" in text
        assert "The server does not start." in text

    def test_a_profiled_server_names_its_profile_and_leaves_it_at_its_end(
        self, tmp_path
    ):
        done, log = _run_language_server(tmp_path, "yappi")

        assert done.returncode == 0, done.stderr
        saved = tmp_path / f"{_STEM_NAME}.yappi-wall.pstat"
        assert saved.read_text() == "pstat profile\n"
        assert f"Profiling with yappi; the profile goes to {saved}" in log.read_text()

    @pytest.mark.parametrize(
        "yappi_py",
        [_YAPPI_SIGNALLED_AS_THE_SAVER_STOPS_PY, _YAPPI_SIGNALLED_AT_ITS_END_PY],
        ids=["as-the-saver-stops", "as-the-tool-stops"],
    )
    def test_a_server_signalled_while_it_saves_its_profile_still_ends(
        self, tmp_path, yappi_py
    ):
        """The handler asks for the save too, on the thread that is saving."""
        (tmp_path / "yappi.py").write_text(yappi_py)

        returncode, files, _pid = run_lsp_child(
            tmp_path,
            hold="return",
            env={
                "IVY_LSP_PROFILE": "yappi",
                "PYTHONPATH": os.pathsep.join((str(tmp_path), ivy_lsp_root())),
            },
        )

        assert returncode == 128 + signal.SIGTERM, read_or_unreadable(files["stderr"])


def _saver_threads() -> list:
    return [t for t in threading.enumerate() if t.name == profile.SAVER_THREAD_NAME]


def _wait_for(predicate, timeout_s: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


@pytest.fixture
def handed_down(monkeypatch, tmp_path):
    """The environment a profiled server hands its spawn children, for a value."""

    def _set(value: str) -> Path:
        monkeypatch.setenv(profile.PROFILE_ENV, value)
        monkeypatch.setenv(profile.STEM_ENV, str(tmp_path / _STEM_NAME))
        return tmp_path / f"{_STEM_NAME}.child-{os.getpid()}"

    return _set


class _SlowStats(_FakeStats):
    """A save that takes a while and counts how many saves run at once."""

    running = 0
    most = 0
    lock = threading.Lock()

    def save(self, path: str, type: str = "ystat") -> None:
        with _SlowStats.lock:
            _SlowStats.running += 1
            _SlowStats.most = max(_SlowStats.most, _SlowStats.running)
        time.sleep(0.05)
        super().save(path, type)
        with _SlowStats.lock:
            _SlowStats.running -= 1


class _SlowYappi(_FakeYappi):
    def get_func_stats(self) -> _FakeStats:
        return _SlowStats(self.calls)


class TestTheChild:
    def test_a_child_profiles_itself_under_the_servers_stem(
        self, yappi_calls, handed_down
    ):
        prefix = handed_down("yappi")

        path = profile.start_child_profile(interval_s=60.0)

        assert path == f"{prefix}.yappi-wall.pstat"
        assert yappi_calls == [("set_clock_type", "wall"), ("start", False, True)]

    def test_a_memray_child_starts_no_saver(self, memray_calls, handed_down):
        prefix = handed_down("memray-native")
        # An earlier test's saver may still be ending.
        assert _wait_for(lambda: _saver_threads() == [])

        path = profile.start_child_profile(interval_s=0.01)

        assert path == f"{prefix}.memray.bin"
        assert memray_calls == [("Tracker", path, True), ("enter",)]
        assert _saver_threads() == []

    @pytest.mark.parametrize("missing", [profile.PROFILE_ENV, profile.STEM_ENV])
    def test_without_both_variables_a_child_starts_nothing(
        self, monkeypatch, caplog, yappi_calls, handed_down, missing
    ):
        handed_down("yappi")
        monkeypatch.delenv(missing)

        assert profile.start_child_profile() is None
        assert yappi_calls == []
        assert caplog.records == []

    @pytest.mark.parametrize("value", ["yappi", "bogus"])
    def test_a_child_that_cannot_start_warns_once_and_runs_unprofiled(
        self, monkeypatch, caplog, handed_down, value
    ):
        handed_down(value)
        monkeypatch.setitem(sys.modules, "yappi", None)

        assert profile.start_child_profile() is None

        warnings = [r for r in caplog.records if r.levelname == "WARNING"]
        assert len(warnings) == 1
        assert (
            warnings[0]
            .getMessage()
            .startswith(
                f"Spawn child {os.getpid()} could not start the {value} profile; it "
                "runs unprofiled:"
            )
        )

    def test_a_yappi_child_saves_on_its_interval_without_exiting(
        self, yappi_calls, handed_down
    ):
        prefix = handed_down("yappi")

        path = Path(profile.start_child_profile(interval_s=0.02))

        assert _wait_for(path.exists)
        saves = [call for call in yappi_calls if call[0] == "save"]
        assert saves and all(written != str(path) for _, written, _ in saves)
        assert ("stop",) not in yappi_calls
        assert sorted(p.name for p in path.parent.iterdir()) == [path.name]
        assert prefix.name in path.name

    def test_the_final_save_stops_the_saver(self, yappi_calls, handed_down):
        handed_down("yappi")
        profile.start_child_profile(interval_s=0.02)
        assert _wait_for(lambda: any(c[0] == "save" for c in yappi_calls))

        profile.save_active()

        assert _wait_for(lambda: _saver_threads() == [])
        settled = len(yappi_calls)
        time.sleep(0.1)
        assert len(yappi_calls) == settled
        assert yappi_calls[-2:][0] == ("stop",)

    def test_the_final_save_ends_the_saver_at_once_not_at_its_next_interval(
        self, yappi_calls, handed_down
    ):
        handed_down("yappi")
        assert _wait_for(lambda: _saver_threads() == [])
        profile.start_child_profile(interval_s=60.0)
        assert len(_saver_threads()) == 1

        profile.save_active()

        assert _wait_for(lambda: _saver_threads() == [], timeout_s=2.0)

    def test_an_interval_save_and_the_final_save_never_overlap(
        self, monkeypatch, handed_down
    ):
        calls: list = []
        monkeypatch.setitem(sys.modules, "yappi", _SlowYappi(calls))
        monkeypatch.setattr(_SlowStats, "running", 0)
        monkeypatch.setattr(_SlowStats, "most", 0)
        handed_down("yappi")
        profile.start_child_profile(interval_s=0.01)
        assert _wait_for(lambda: _SlowStats.running == 1)

        profile.save_active()

        assert _SlowStats.most == 1
        assert calls[-2] == ("stop",)


class TestTheChildEntries:
    """Where the index pools' workers and the compile worker start and save."""

    @pytest.fixture
    def has_parent(self, monkeypatch):
        import multiprocessing

        monkeypatch.setattr(multiprocessing, "parent_process", lambda: object())

    def test_a_pool_workers_initializer_starts_the_profile(
        self, yappi_calls, handed_down, monkeypatch
    ):
        from ivy_lsp.infra.utils import process

        monkeypatch.setattr(process, "exit_when_parent_dies", lambda: None)
        prefix = handed_down("yappi")

        process.worker_init(list(sys.path))
        profile.save_active()

        assert Path(f"{prefix}.yappi-wall.pstat").read_text() == "pstat profile\n"

    def test_a_pool_workers_initializer_never_raises_when_the_profile_fails(
        self, monkeypatch, caplog
    ):
        from ivy_lsp.infra.utils import process

        def _broken(*_args, **_kwargs):
            raise RuntimeError("can't start new thread")

        monkeypatch.setattr(process, "exit_when_parent_dies", lambda: None)
        monkeypatch.setattr(profile, "start_child_profile", _broken)

        with caplog.at_level("WARNING", logger=process.logger.name):
            process.worker_init(list(sys.path))

        assert (
            "Index worker could not start its profile: RuntimeError: can't start "
            "new thread"
        ) in caplog.text

    @pytest.mark.usefixtures("has_parent")
    def test_a_worker_whose_parent_dies_saves_before_it_exits(
        self, yappi_calls, handed_down
    ):
        from ivy_lsp.infra.utils.process import exit_when_parent_dies

        handed_down("yappi")
        saved = Path(profile.start_child_profile(interval_s=60.0))
        exits: list = []

        thread = exit_when_parent_dies(
            wait_for_parent_exit=lambda: True,
            exit_=lambda code: exits.append((code, saved.exists())),
        )
        assert thread is not None
        thread.join(timeout=5)

        assert exits == [(0, True)]

    @pytest.mark.parametrize("compile_raises", [False, True])
    def test_the_compile_worker_profiles_the_compile_and_saves_at_its_end(
        self, yappi_calls, handed_down, monkeypatch, compile_raises
    ):
        from ivy_lsp.core.compilation import compiler_manager, worker

        saved = Path(f"{handed_down('yappi')}.yappi-wall.pstat")
        compiled: list = []

        def _compile(source, filename, *_rest) -> None:
            compiled.append((filename, saved.exists()))
            if compile_raises:
                raise RuntimeError("the compile broke")

        monkeypatch.setattr(worker, "compiler_worker", _compile)

        if compile_raises:
            with pytest.raises(RuntimeError, match="the compile broke"):
                compiler_manager._worker_entry("src", "a.ivy", None, None, "/scratch")
        else:
            compiler_manager._worker_entry("src", "a.ivy", None, None, "/scratch")

        assert compiled == [("a.ivy", False)]
        assert yappi_calls[:2] == [("set_clock_type", "wall"), ("start", False, True)]
        assert saved.read_text() == "pstat profile\n"


# The spawn child's target, in a module the child can import: a function
# defined in a ``-c`` script is not importable in a spawn child.
_CHILD_TARGET_PY = """\
from ivy_lsp.infra.observability import profile


def run():
    profile.start_child_profile()
"""

_SPAWNING_SERVER = """\
import multiprocessing
import sys

import p13_child_target
from ivy_lsp.infra.observability import profile

profile.start_server_profile("yappi", sys.argv[1])
child = multiprocessing.get_context("spawn").Process(target=p13_child_target.run)
child.start()
child.join(60)
print(child.pid)
sys.exit(child.exitcode)
"""


class TestASpawnChild:
    def test_a_spawn_child_of_a_profiled_server_leaves_its_own_profile(self, tmp_path):
        fakes = tmp_path / "fakes"
        fakes.mkdir()
        (fakes / "p13_child_target.py").write_text(_CHILD_TARGET_PY)

        done = _run_python(tmp_path, _SPAWNING_SERVER, str(tmp_path / _LOG_NAME))

        assert done.returncode == 0, done.stderr
        child_pid = int(done.stdout.split()[-1])
        assert sorted(p.name for p in tmp_path.glob("*.pstat")) == [
            f"{_STEM_NAME}.child-{child_pid}.yappi-wall.pstat",
            f"{_STEM_NAME}.yappi-wall.pstat",
        ]


class TestPlysNullLoggersUnderYappi:
    """yappi reads a profiled method's class; ply's NullLogger answered it with itself.

    ply.lex and ply.yacc each define a NullLogger whose ``__getattribute__`` answers
    every name, ``__class__`` included, with the logger; the Ivy lexer builds one at
    import, and every yappi-profiled engine process died there by SIGSEGV.
    """

    @pytest.mark.parametrize("value", ["yappi", "yappi-cpu"])
    def test_a_yappi_start_quiets_both_loggers_before_yappi_starts(
        self, monkeypatch, tmp_path, value
    ):
        seen: list = []

        class _Recording(_FakeYappi):
            def start(self, builtins: bool = False, profile_threads: bool = True):
                seen.extend(
                    "__getattribute__" in cls.__dict__
                    for cls in (ply.lex.NullLogger, ply.yacc.NullLogger)
                )
                super().start(builtins, profile_threads)

        monkeypatch.setitem(sys.modules, "yappi", _Recording([]))

        profile.start_server_profile(value, str(tmp_path / _LOG_NAME))

        assert seen == [False, False]

    @pytest.mark.parametrize("module", [ply.lex, ply.yacc], ids=["lex", "yacc"])
    def test_a_quieted_logger_still_swallows_every_call_and_names_its_class(
        self, yappi_calls, tmp_path, module
    ):
        profile.start_server_profile("yappi", str(tmp_path / _LOG_NAME))
        log = module.NullLogger()

        assert log.__class__ is module.NullLogger
        assert log.warning("%s is ignored", 1) is log
        assert log.error is log
        assert log("anything") is log

    def test_a_logger_built_before_the_start_is_quieted_too(
        self, yappi_calls, tmp_path
    ):
        early = ply.lex.NullLogger()

        profile.start_server_profile("yappi", str(tmp_path / _LOG_NAME))

        assert early.__class__ is ply.lex.NullLogger

    def test_a_yappi_child_quiets_them_too(self, yappi_calls, handed_down):
        handed_down("yappi-cpu")

        profile.start_child_profile(interval_s=60.0)

        assert "__getattribute__" not in ply.lex.NullLogger.__dict__
        assert "__getattribute__" not in ply.yacc.NullLogger.__dict__

    @pytest.mark.parametrize("value", ["memray", "memray-native", ""])
    def test_memray_and_an_unprofiled_server_leave_them_as_they_are(
        self, memray_calls, tmp_path, value
    ):
        profile.start_server_profile(value, str(tmp_path / _LOG_NAME))

        assert "__getattribute__" in ply.lex.NullLogger.__dict__
        assert "__getattribute__" in ply.yacc.NullLogger.__dict__
