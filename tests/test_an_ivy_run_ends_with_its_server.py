"""An Ivy run ends by itself once the server that started it has died.

The server is a process of its own that a test kills, as the system does to one it must
stop. It starts its runs as the engine does, and Ivy is a stand-in: importing one of its
modules starts a command that ignores SIGTERM and has a child, then computes for a
minute.

The experiment of ``ivy_iut_test`` is the exception. PANTHER, a stand-in here too, is
asked to end when its server ends in order, and is left alone when its server is killed.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from ivy_lsp.core.ivy_run import ServerInterpreter
from ivy_lsp.infra.config import reset_config
from ivy_lsp.infra.utils.async_subprocess import ending_with_server
from tests.helpers.iut_tool import panther_root
from tests.helpers.stand_in_runs import STUBBORN

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("clean_child_env")]

_SERVER = """
import asyncio, sys
from ivy_lsp.core.ivy_run import IvyRunner, RunWorkspace, ServerInterpreter

runner = IvyRunner(ServerInterpreter(), lambda: RunWorkspace(None, None))
asyncio.run(getattr(runner, sys.argv[1])(sys.argv[2], timeout=60.0))
"""

#: It notes its process id, starts *command*, and keeps Python busy.
_COMPUTES = """
import os, subprocess, time
with open({noted!r}, "w") as f:
    f.write(str(os.getpid()))
subprocess.Popen([{command!r}])
end = time.monotonic() + 60
while time.monotonic() < end:
    pass
"""

#: It says that it runs, waits to be asked, and answers a second later.
_ANSWERS = """
import os, time
os.mkdir({folder!r} + "/runs")
end = time.monotonic() + 60
while not os.path.exists({folder!r} + "/asked") and time.monotonic() < end:
    time.sleep(0.02)
time.sleep(1)
os.mkdir({folder!r} + "/answered")
"""

#: The real entry point, whose server makes one call of ``ivy_iut_test``. The Language
#: Server reads the end of its input once the experiment runs. The folder ``registered``
#: says that a shutdown knows of the experiment, which can run a moment before that. The
#: word ``signalled`` or ``stuck`` has a SIGTERM reach the engine in that moment, whose
#: terminal is gone. ``signalled`` makes the moment half a second and has the engine
#: wait longer than any machine needs; ``stuck`` keeps the start from its end.
_ENGINE = """
import asyncio, os, signal, sys, threading, time
from pathlib import Path
from ivy_lsp.infra.utils import async_subprocess
from tests.helpers.iut_tool import iut_test_tool

mode, folder, root, start = sys.argv[1:]
# A test run under nohup would hand on that hang-ups are ignored.
signal.signal(signal.SIGHUP, signal.SIG_DFL)
register_pid = async_subprocess.register_pid
write = os.write

def write_but_not_to_the_terminal(fd, data):
    if fd == 2:
        raise OSError("the terminal is gone")
    return write(fd, data)

def register_and_say_so(*args, **kwargs):
    if start != "undisturbed":
        while not Path(folder, "runs").exists():
            time.sleep(0.02)
        os.write = write_but_not_to_the_terminal
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(60 if start == "stuck" else 0.5)
    register_pid(*args, **kwargs)
    Path(folder, "registered").mkdir()

async_subprocess.register_pid = register_and_say_so
if start == "signalled":
    async_subprocess.START_WAIT_SECS = 30.0

def experiment(**_):
    call = iut_test_tool(root)(protocol="bgp", test_name="t", iut_name="frr_bgp")
    asyncio.run(call)

def until_the_end_of_input(_server):
    threading.Thread(target=experiment, daemon=True).start()
    while not all(Path(folder, name).exists() for name in ("runs", "registered")):
        time.sleep(0.02)

if mode == "--mcp":
    import ivy_lsp.mcp.startup
    ivy_lsp.mcp.startup.start_mcp = experiment
else:
    from ivy_lsp.lsp.server import IvyLanguageServer
    IvyLanguageServer.start_io = until_the_end_of_input
sys.argv = ["ivy_lsp", mode, "--workspace", root]
from ivy_lsp.__main__ import main
main()
"""

#: ``panther run`` as far as its end goes: the first SIGTERM raises SystemExit, and the
#: clean-up logs to both outputs and runs a command. It begins once the engine is gone,
#: so nobody reads those outputs any more.
_EXPERIMENT = """
import logging, os, signal, subprocess, sys, time
from pathlib import Path

engine, folder = os.getppid(), Path({folder!r})
outputs = [logging.StreamHandler(stream) for stream in (sys.stdout, sys.stderr)]
logging.basicConfig(handlers=outputs)

def stop(signum, _frame):
    signal.signal(signum, lambda *_: None)
    raise SystemExit(128 + signum)

def wait_until(condition):
    end = time.monotonic() + 30
    while not condition() and time.monotonic() < end:
        time.sleep(0.02)

signal.signal(signal.SIGTERM, stop)
how = "stopped"
try:
    (folder / "runs").touch()
    wait_until((folder / "finish").exists)
    how = "finished"
finally:
    wait_until(lambda: os.getppid() != engine)
    logging.warning("removing the containers")
    done = subprocess.run(["sh", "-c", "sleep 0.2; echo removed"], capture_output=True)
    logging.warning("removed the containers")
    ended = f"{{how}}, and its command ended with {{done.returncode}}"
    (folder / "part").write_text(ended)
    (folder / "part").rename(folder / "ended")
"""


@pytest.fixture
def server(tmp_path):
    """Start a server that makes one Ivy run, and end it after the test.

    Yields:
        A function of the run's name and the text of Ivy's modules that gives the
        server's process.
    """
    started: list[subprocess.Popen] = []

    def start(run: str, ivy_module: str) -> subprocess.Popen:
        ivy = tmp_path / "stand-in-ivy" / "ivy"
        ivy.mkdir(parents=True)
        (ivy / "__init__.py").touch()
        for name in ("ivy_check", "ivy_to_cpp", "ivy_show"):
            (ivy / f"{name}.py").write_text(ivy_module)
        model = tmp_path / "model.ivy"
        model.write_text("#lang ivy1.7\n")
        path = os.pathsep.join([str(ivy.parent), *sys.path])
        started.append(
            subprocess.Popen(
                [sys.executable, "-c", _SERVER, run, str(model)],
                env={**os.environ, "PYTHONPATH": path},
                start_new_session=True,
            )
        )
        return started[-1]

    yield start
    for process in started:
        process.kill()
        process.wait()


async def _appears(path: Path) -> None:
    deadline = time.monotonic() + 30
    while not path.exists():
        assert time.monotonic() < deadline, f"{path.name} never came"
        await asyncio.sleep(0.02)


@pytest.mark.parametrize("run", ["check", "compile", "show", "probe"])
async def test_a_run_ends_with_a_server_that_is_killed(server, stand_in, tmp_path, run):
    command = stand_in(STUBBORN)
    noted = tmp_path / "ivy-pid"
    process = server(run, _COMPUTES.format(noted=str(noted), command=str(command.path)))
    running = [*await command.started(), int(noted.read_text())]
    try:
        process.kill()
        process.wait()
        assert await command.left(within=20.0, of=running) == []
    finally:
        for pid in await command.left(within=0.0, of=running):
            os.kill(pid, signal.SIGKILL)


async def test_a_run_goes_on_while_its_server_stands_still(server, tmp_path):
    """A server that answers nothing for a while has not died."""
    process = server("check", _ANSWERS.format(folder=str(tmp_path)))
    await _appears(tmp_path / "runs")
    process.send_signal(signal.SIGSTOP)
    try:
        (tmp_path / "asked").touch()
        await _appears(tmp_path / "answered")
    finally:
        process.send_signal(signal.SIGCONT)


@pytest.fixture
def engine(tmp_path):
    """Start an engine that runs one experiment, and end both after the test.

    Yields:
        A function of the engine's mode, the words its command line starts with and what
        meets the start of the experiment that gives the engine's process.
    """
    program = tmp_path / "experiment.py"
    program.write_text(_EXPERIMENT.format(folder=str(tmp_path)))
    command = shlex.join([sys.executable, str(program)])
    _root, submodule = panther_root(tmp_path, f"#!/bin/sh\nexec {command}\n")
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(sys.path),
        "IVY_LSP_LOG_FILE": str(tmp_path / "engine.log"),
        "IVY_LSP_RUNTIME_DIR": str(tmp_path / "runtime"),
        "IVY_OBSERVABILITY_DIR": str(tmp_path / "observability"),
        "IVY_WORKSPACE_ROOT": str(submodule),
        "IVY_SESSION_ID": "an-engine-of-a-test",
        # An engine that is gone removes no temporary folder of its call.
        "TMPDIR": str(tmp_path),
    }
    started: list[subprocess.Popen] = []

    def start(
        mode: str, *under: str, experiment_start: str = "undisturbed"
    ) -> subprocess.Popen:
        words = [sys.executable, "-c", _ENGINE, mode, str(tmp_path), str(submodule)]
        words.append(experiment_start)
        started.append(
            subprocess.Popen(
                [*under, *words],
                env=env,
                stdin=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        )
        return started[-1]

    yield start
    (tmp_path / "finish").touch()
    for process in started:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()


@pytest.mark.parametrize(
    "ends_by", ["SIGTERM", "SIGINT", "SIGHUP", "end of input", "loss of the parent"]
)
async def test_an_experiment_cleans_up_after_an_engine_that_ends_in_order(
    engine, tmp_path, ends_by
):
    """Its containers are its own to remove, so it is asked and not killed."""
    if ends_by == "end of input":
        engine("--lsp-only")
    else:
        # The shell is the engine's parent until it is killed.
        under = ["/bin/sh", "-c", '"$@" & wait', "sh"]
        process = engine("--mcp", *(under if ends_by == "loss of the parent" else []))
        await _appears(tmp_path / "runs")
        await _appears(tmp_path / "registered")
        if ends_by == "loss of the parent":
            process.kill()
        else:
            process.send_signal(signal.Signals[ends_by])
    await _appears(tmp_path / "ended")

    ended = (tmp_path / "ended").read_text()
    assert ended == "stopped, and its command ended with 0"


#: The thread that starts the experiment: the one a signal interrupts, or another.
_EITHER_THREAD = pytest.mark.parametrize("mode", ["--mcp", "--lsp-only"])


@_EITHER_THREAD
async def test_an_experiment_that_has_just_started_is_asked_to_end(
    engine, tmp_path, mode
):
    """The signal arrives when it runs and no shutdown knows of it yet."""
    process = engine(mode, experiment_start="signalled")
    await _appears(tmp_path / "ended")

    ended = (tmp_path / "ended").read_text()
    assert ended == "stopped, and its command ended with 0"
    assert process.wait(timeout=30) == 143


@_EITHER_THREAD
def test_a_start_that_never_finishes_does_not_hold_the_engine(engine, mode):
    process = engine(mode, experiment_start="stuck")
    assert process.wait(timeout=45) == 143


async def test_an_experiment_runs_to_its_end_when_its_engine_is_killed(
    engine, tmp_path
):
    process = engine("--mcp")
    await _appears(tmp_path / "runs")
    process.kill()
    process.wait()
    (tmp_path / "finish").touch()
    await _appears(tmp_path / "ended")

    ended = (tmp_path / "ended").read_text()
    assert ended == "finished, and its command ended with 0"


async def _python(program: str, folder: Path, timeout: float = 30.0):
    return await ServerInterpreter().run(
        [sys.executable, "-c", program],
        cwd=str(folder),
        env=None,
        timeout=timeout,
        slot=False,
        name="stand-in",
    )


async def test_a_run_that_is_cut_short_still_has_time_to_tidy_up(tmp_path, monkeypatch):
    monkeypatch.setenv("IVY_LSP_CANCEL_GRACE", "20")
    reset_config()
    program = (
        "import os, signal, sys, time\n"
        "def tidy(*_):\n"
        "    time.sleep(0.3)\n"
        "    os.mkdir('tidied')\n"
        "    sys.exit()\n"
        "signal.signal(signal.SIGTERM, tidy)\n"
        "os.mkdir('ready')\n"
        "time.sleep(60)\n"
    )
    run = asyncio.ensure_future(_python(program, tmp_path))
    await _appears(tmp_path / "ready")
    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run

    assert (tmp_path / "tidied").exists()


async def test_no_run_leaves_a_file_open_in_the_server(tmp_path):
    async def three_endings() -> int:
        ended = await _python("pass", tmp_path)
        assert ended.ok and not ended.timed_out
        await _python("import time; time.sleep(60)", tmp_path, timeout=0.2)
        await ServerInterpreter().run(
            [str(tmp_path / "no-such-python"), "-c", "pass"],
            cwd=str(tmp_path),
            env=None,
            timeout=30.0,
            slot=False,
            name="stand-in",
        )
        return len(os.listdir("/dev/fd"))

    # The first round also opens what the event loop keeps.
    assert await three_endings() == await three_endings()


def test_a_command_line_run_by_hand_leaves_its_caller_alone():
    """In its caller's own group, with an input that ends at once."""
    command = ending_with_server(
        [sys.executable, "-c", "import time; time.sleep(60)", "an argument"]
    )
    caller = (
        "import subprocess, sys\n"
        "run = subprocess.run(sys.argv[1:], stdin=subprocess.DEVNULL)\n"
        "print('the caller read', run.returncode)\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", caller, *command],
        env=dict(os.environ),
        start_new_session=True,
        stdout=subprocess.PIPE,
        text=True,
        timeout=60,
    )
    assert done.stdout == "the caller read 1\n"
