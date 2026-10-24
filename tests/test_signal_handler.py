"""One fast signal handler for SIGINT and SIGTERM (engine-landing ticket 05).

In April a SIGTERM landed while the SIGINT teardown was inside
``sys.stderr.write``; the handler's own ``sys.stderr.write`` then raised
``RuntimeError: reentrant call`` and the process stayed alive until SIGKILL.
SIGINT had no handler at all, so a ``kill -INT`` died by ``KeyboardInterrupt``
with no cleanup of its own.

The fix (ticket 43, rulings 2 and 5): one handler for both signals, built by
``_make_signal_handler``, writes a ``[SIGINT]``/``[SIGTERM]``-tagged line with
``os.write(2, ...)`` inside ``try`` and hands over to cleanup-and-exit in
``finally`` -- no ``except``. ``_cleanup_and_exit`` runs the cleanup actions
and reaches ``os._exit`` whatever they raise.

The in-process tests call the handler object directly; they never register it
with ``signal.signal`` (that would replace pytest's own SIGINT handling). The
child-process tests run the real ``ivy_lsp.__main__.main()`` with the sidecar
and the LSP stdio loop faked, then signal it. ``test_port_file_cleanup``
reuses the child harness below.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import uuid

import pytest
from _silent_handlers import find_silent_broad_handlers

pytestmark = pytest.mark.unit

CHILD_PORT = 19999  # never bound: the fake sidecar only writes it to a file
_READY_TIMEOUT_S = 60
_EXIT_TIMEOUT_S = 30

# The child runs the real entry point. Before importing ``ivy_lsp.__main__``
# it replaces the sidecar start (which would write under /tmp and bind a
# port) with one that writes a tmp_path port file (and a session slot beside
# it when asked), optionally replaces
# ``_remove_port_file`` with a spy that records its arguments, and replaces
# the blocking call of the chosen mode (``IvyLanguageServer.start_io`` for
# the sidecar host, ``start_mcp`` for the ``--mcp`` delegator) with one that
# writes a ready marker and then returns or sleeps until signalled. With
# ``hold="serve"`` the real ``start_io`` runs pygls on the child's stdin,
# after the ready marker. When asked, it also prepares one flat staging
# directory under its own ``TMPDIR`` and records its path, and registers an
# ``atexit`` marker just before ``main()``: the marker exists after exit only
# when the interpreter's own exit ran.
_CHILD_SCRIPT = r"""
import json
import sys
import threading
import time

cfg = json.loads(sys.argv[1])


class _RaisingStream:
    def write(self, *_args, **_kwargs):
        raise RuntimeError("reentrant call")

    def flush(self):
        raise RuntimeError("reentrant call")


def _hold(*_args, **_kwargs):
    with open(cfg["ready"], "w"):
        pass
    if cfg["hold"] == "return":
        return None
    if cfg["hold"] == "raising_stderr":
        sys.stderr = _RaisingStream()
    while True:
        time.sleep(0.2)


import ivy_lsp.mcp.sidecar as sidecar


def _fake_start_mcp_http_thread(lsp_server, port=0):
    with open(cfg["port_file"], "w") as fh:
        fh.write(str(cfg["port"]))
    if cfg["session_slot"]:
        with open(cfg["session_slot"], "w") as fh:
            fh.write(str(cfg["port"]))
    return (
        threading.Thread(target=lambda: None),
        cfg["port"],
        cfg["port_file"],
        cfg["session_slot"],
    )


sidecar.start_mcp_http_thread = _fake_start_mcp_http_thread

if cfg["spy"]:

    def _spy_remove_port_file(*args):
        with open(cfg["spy"], "a") as fh:
            fh.write(json.dumps(list(args)) + "\n")
        return True

    sidecar._remove_port_file = _spy_remove_port_file

if cfg["delegator"]:
    import ivy_lsp.mcp.startup as startup

    startup.start_mcp = _hold
elif cfg["hold"] == "serve":
    from ivy_lsp.lsp.server import IvyLanguageServer

    _serve = IvyLanguageServer.start_io

    def _ready_then_serve(self, *args, **kwargs):
        with open(cfg["ready"], "w"):
            pass
        return _serve(self, *args, **kwargs)

    IvyLanguageServer.start_io = _ready_then_serve
else:
    from ivy_lsp.lsp.server import IvyLanguageServer

    IvyLanguageServer.start_io = _hold

if cfg["staging_record"]:
    from ivy_lsp.core.staging.flat import FlatStagingStrategy

    _strategy = FlatStagingStrategy()
    _staged = _strategy.prepare([], cfg["workspace"])
    with open(cfg["staging_record"], "w") as fh:
        fh.write(_staged.staging_dir)

sys.argv = cfg["argv"]

import ivy_lsp.__main__ as entry

if cfg["closing_marker"]:
    import logging

    class _MarkOnClose(logging.Handler):
        def emit(self, record):
            pass

        def close(self):
            with open(cfg["closing_marker"], "w"):
                pass
            super().close()

    logging.getLogger("tests.clean_end.closing").addHandler(_MarkOnClose())

if cfg["atexit_marker"]:
    import atexit

    def _mark_interpreter_exit():
        with open(cfg["atexit_marker"], "w"):
            pass

    atexit.register(_mark_interpreter_exit)

entry.main()
"""


def _ivy_lsp_root() -> str:
    """The checkout the test process imports ``ivy_lsp`` from."""
    import ivy_lsp

    return os.path.dirname(os.path.dirname(os.path.abspath(ivy_lsp.__file__)))


def _read(path) -> str:
    try:
        return path.read_text(errors="replace")
    except OSError:
        return "<unreadable>"


def run_lsp_child(
    tmp_path,
    *,
    hold,
    sig=None,
    delegator=False,
    spy=False,
    session_slot=False,
    atexit_marker=False,
    staging=False,
    stdin_bytes=None,
    closing_marker=False,
):
    """Run the real ``ivy_lsp.__main__.main()`` in a child until it exits.

    Args:
        tmp_path: Directory for every file the child reads or writes.
        hold: What the faked blocking call does after writing the ready
            marker: ``"return"``, ``"loop"`` (sleep until signalled), or
            ``"raising_stderr"`` (replace ``sys.stderr`` with an object whose
            ``write``/``flush`` raise ``RuntimeError``, then loop). ``"serve"``
            fakes nothing: the real ``start_io`` runs pygls on the child's
            stdin once the ready marker is written.
        sig: Signal sent once the child is ready; None lets it exit alone.
        delegator: Run as the ``--mcp`` delegator instead of the sidecar host.
        spy: Replace ``ivy_lsp.mcp.sidecar._remove_port_file`` with a spy.
        session_slot: Have the faked sidecar start write a session slot too
            and return its path, as a host with a confirmed owner does.
        atexit_marker: Have the child register an ``atexit`` function just
            before ``main()`` that writes ``files["atexit_marker"]``.
        staging: Have the child prepare one flat staging directory under its
            own ``TMPDIR`` before ``main()`` and record its path in
            ``files["staging_record"]``.
        stdin_bytes: Written to the child's stdin once it is ready; stdin
            then stays open until the child has exited. None gives the child
            ``DEVNULL``, an immediate end of input.
        closing_marker: Have the child attach, to a logger that is not the
            root, a handler whose ``close()`` writes ``files["closing_marker"]``.

    Returns:
        ``(returncode, files, pid)``; ``files`` maps ``port_file``,
        ``session_slot``, ``pid_file``, ``spy``, ``stderr``, ``log``,
        ``atexit_marker``, ``staging_record`` and ``closing_marker`` to their
        paths.
    """
    run_dir = tmp_path / "child"
    run_dir.mkdir()
    workspace = run_dir / "ws"
    workspace.mkdir()
    files = {
        "ready": run_dir / "ready",
        "port_file": run_dir / "ivy-mcp-test.port",
        "session_slot": run_dir / "ivy-sidecar-test.port",
        "pid_file": run_dir / "server.pid",
        "spy": run_dir / "spy.jsonl",
        "stdout": run_dir / "stdout.txt",
        "stderr": run_dir / "stderr.txt",
        "log": run_dir / "ivy-lsp.log",
        "atexit_marker": run_dir / "atexit-ran",
        "staging_record": run_dir / "staging-dir.txt",
        "closing_marker": run_dir / "handler-closed",
    }
    # Pre-written, as the launcher does, with a live PID (this process).
    files["pid_file"].write_text(str(os.getpid()))
    argv = ["ivy_lsp"]
    if delegator:
        argv += ["--mcp", "--workspace", str(workspace)]
    cfg = {
        "hold": hold,
        "delegator": delegator,
        "argv": argv,
        "port": CHILD_PORT,
        "ready": str(files["ready"]),
        "port_file": str(files["port_file"]),
        "session_slot": str(files["session_slot"]) if session_slot else None,
        "spy": str(files["spy"]) if spy else None,
        "workspace": str(workspace),
        "atexit_marker": str(files["atexit_marker"]) if atexit_marker else None,
        "staging_record": str(files["staging_record"]) if staging else None,
        "closing_marker": str(files["closing_marker"]) if closing_marker else None,
    }
    # The child runs without coverage. pytest-cov's COV_CORE_* and coverage's
    # COVERAGE_* variables would start it there through the venv's .pth
    # hooks, but a signalled child leaves by os._exit and never saves, and the
    # hooks' statement-only data does not combine with the suite's branch data:
    # either way the parent's combine step raised INTERNALERROR.
    env = {
        key: value
        for key, value in os.environ.items()
        # A plugin option inherited from a live session would steer the
        # child engine (Statusline Repair ticket 24).
        if not key.startswith(("COV_CORE_", "COVERAGE_", "CLAUDE_PLUGIN_OPTION_"))
    }
    env.update(
        {
            "IVY_LSP_LOG_FILE": str(files["log"]),
            # A level above INFO drops the clean end's last line from the log,
            # as it drops every startup milestone.
            "IVY_LSP_LOG_LEVEL": "INFO",
            "IVY_OBSERVABILITY_DIR": str(run_dir / "obs"),
            "IVY_PID_FILE": str(files["pid_file"]),
            "IVY_WORKSPACE_ROOT": str(workspace),
            "IVY_SESSION_ID": f"e05-test-{uuid.uuid4().hex}",
            "PYTHONPATH": os.pathsep.join(
                p for p in (_ivy_lsp_root(), env.get("PYTHONPATH")) if p
            ),
        }
    )
    if staging:
        # The child's staging directory, and its stale-directory sweep, stay
        # inside run_dir.
        child_tmp = run_dir / "tmp"
        child_tmp.mkdir()
        env["TMPDIR"] = str(child_tmp)
    with open(files["stdout"], "wb") as out, open(files["stderr"], "wb") as err:
        proc = subprocess.Popen(
            [sys.executable, "-c", _CHILD_SCRIPT, json.dumps(cfg)],
            cwd=str(run_dir),
            env=env,
            stdin=subprocess.DEVNULL if stdin_bytes is None else subprocess.PIPE,
            stdout=out,
            stderr=err,
        )
    try:
        deadline = time.monotonic() + _READY_TIMEOUT_S
        while not files["ready"].exists():
            if proc.poll() is not None:
                # A child at end of input may be gone before the next look.
                if files["ready"].exists():
                    break
                pytest.fail(
                    f"child exited (rc={proc.returncode}) before it was ready; "
                    f"stderr:\n{_read(files['stderr'])}"
                )
            if time.monotonic() > deadline:
                pytest.fail(
                    f"child not ready after {_READY_TIMEOUT_S}s; "
                    f"stderr:\n{_read(files['stderr'])}"
                )
            time.sleep(0.05)
        if stdin_bytes is not None:
            proc.stdin.write(stdin_bytes)
            proc.stdin.flush()
        if sig is not None:
            proc.send_signal(sig)
        try:
            returncode = proc.wait(timeout=_EXIT_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            pytest.fail(
                f"child still alive {_EXIT_TIMEOUT_S}s after "
                f"{'exit' if sig is None else signal.Signals(sig).name}; "
                f"stderr:\n{_read(files['stderr'])}"
            )
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        if proc.stdin is not None:
            proc.stdin.close()
    return returncode, files, proc.pid


def spy_calls(files) -> list:
    """The argument lists the child's ``_remove_port_file`` spy recorded."""
    if not files["spy"].exists():
        return []
    return [json.loads(line) for line in files["spy"].read_text().splitlines()]


class _Exited(Exception):
    """Stands in for ``os._exit``: raised where the real call never returns."""

    def __init__(self, code: int) -> None:
        super().__init__(code)
        self.code = code


def _fake_cleanup_and_exit(code: int) -> None:
    raise _Exited(code)


class _RaisingStream:
    """A ``sys.stderr`` whose every write raises, as a reentrant write does."""

    def write(self, *_args, **_kwargs):
        raise RuntimeError("reentrant call")

    def flush(self):
        raise RuntimeError("reentrant call")


class _OsProxy:
    """The real ``os`` module, except for the attributes passed in.

    Installed as ``ivy_lsp.__main__.os`` so a test can make ``os.write`` or
    ``os._exit`` raise there without patching them for pytest itself.
    """

    def __init__(self, **overrides) -> None:
        self.__dict__.update(overrides)

    def __getattr__(self, name):
        return getattr(os, name)


def _tagged_line(sig: signal.Signals, pid: int) -> str:
    return (
        f"[{sig.name}] Server received signal {int(sig)} "
        f"(PID={pid}). Shutting down.\n"
    )


class TestHandlerInProcess:
    @pytest.mark.parametrize(
        "sig, code",
        [(signal.SIGINT, 130), (signal.SIGTERM, 143)],
        ids=["SIGINT", "SIGTERM"],
    )
    def test_writes_the_tagged_line_to_fd2_then_exits(self, capfd, sig, code):
        from ivy_lsp.__main__ import _make_signal_handler

        handler = _make_signal_handler(_fake_cleanup_and_exit)

        with pytest.raises(_Exited) as exited:
            handler(int(sig), None)

        assert exited.value.code == code
        assert capfd.readouterr().err == _tagged_line(sig, os.getpid())

    def test_sigterm_line_is_byte_identical_to_the_historical_one(self, capfd):
        """Ticket 43, ruling 5: SIGTERM lines keep their exact old bytes."""
        from ivy_lsp.__main__ import _make_signal_handler

        handler = _make_signal_handler(_fake_cleanup_and_exit)

        with pytest.raises(_Exited):
            handler(15, None)

        expected = b"[SIGTERM] Server received signal 15 (PID=%d). Shutting down.\n"
        assert capfd.readouterr().err.encode() == expected % os.getpid()

    def test_exits_when_the_write_raises_reentrant_call(self, monkeypatch):
        """The April failure: the write raises, the handler still exits."""
        import ivy_lsp.__main__ as entry

        def _reentrant_write(fd, data):
            raise RuntimeError("reentrant call")

        monkeypatch.setattr(entry, "os", _OsProxy(write=_reentrant_write))
        handler = entry._make_signal_handler(_fake_cleanup_and_exit)

        with pytest.raises(_Exited) as exited:
            handler(int(signal.SIGINT), None)

        assert exited.value.code == 130

    def test_ignores_a_raising_sys_stderr(self, capfd, monkeypatch):
        from ivy_lsp.__main__ import _make_signal_handler

        monkeypatch.setattr(sys, "stderr", _RaisingStream())
        handler = _make_signal_handler(_fake_cleanup_and_exit)

        with pytest.raises(_Exited) as exited:
            handler(int(signal.SIGINT), None)

        assert exited.value.code == 130
        assert capfd.readouterr().err == _tagged_line(signal.SIGINT, os.getpid())


class TestCleanupAndExit:
    def test_runs_every_action_in_order_then_exits(self, monkeypatch):
        import ivy_lsp.__main__ as entry

        calls = []

        def _exit(code):
            raise _Exited(code)

        monkeypatch.setattr(entry, "kill_all_registered", lambda: calls.append("kill"))
        monkeypatch.setattr(
            entry, "kill_multiprocessing_children", lambda: calls.append("children")
        )
        monkeypatch.setattr(entry, "os", _OsProxy(_exit=_exit))

        with pytest.raises(_Exited) as exited:
            entry._cleanup_and_exit(
                [lambda: calls.append("first"), lambda: calls.append("second")], 143
            )

        assert exited.value.code == 143
        assert calls == ["kill", "children", "first", "second"]

    def test_reaches_os_exit_when_an_action_raises(self, monkeypatch):
        import ivy_lsp.__main__ as entry

        calls = []

        def _exit(code):
            raise _Exited(code)

        def _failing_action():
            calls.append("action")
            raise ValueError("cleanup action failed")

        # Never the real kill_all_registered: it SIGKILLs the process group of
        # every PID in a process-wide registry other tests may have filled.
        monkeypatch.setattr(entry, "kill_all_registered", lambda: calls.append("kill"))
        # Never the real one either: it SIGKILLs this process's multiprocessing
        # children, which other tests may own.
        monkeypatch.setattr(
            entry, "kill_multiprocessing_children", lambda: calls.append("children")
        )
        monkeypatch.setattr(entry, "os", _OsProxy(_exit=_exit))

        with pytest.raises(_Exited) as exited:
            entry._cleanup_and_exit([_failing_action], 130)

        assert exited.value.code == 130
        assert calls == ["kill", "children", "action"]


class TestSignalledChild:
    @pytest.mark.parametrize(
        "sig, code",
        [(signal.SIGINT, 130), (signal.SIGTERM, 143)],
        ids=["SIGINT", "SIGTERM"],
    )
    def test_exits_with_the_tagged_line_and_removes_pid_and_port_files(
        self, tmp_path, sig, code
    ):
        returncode, files, pid = run_lsp_child(tmp_path, hold="loop", sig=sig)

        stderr = _read(files["stderr"])
        assert returncode == code, stderr
        assert _tagged_line(sig, pid) in stderr
        assert not files["pid_file"].exists()
        assert not files["port_file"].exists()

    def test_sigint_exits_even_when_sys_stderr_raises(self, tmp_path):
        returncode, files, pid = run_lsp_child(
            tmp_path, hold="raising_stderr", sig=signal.SIGINT
        )

        stderr = _read(files["stderr"])
        assert returncode == 130, stderr
        assert _tagged_line(signal.SIGINT, pid) in stderr


class TestNoSilentBroadHandlers:
    """Ticket 16 ruling 1: no silent broad ``except`` in a file 05 touches."""

    def test_main_has_no_silent_broad_handlers(self):
        path = os.path.join(os.path.dirname(__file__), "..", "ivy_lsp", "__main__.py")
        assert find_silent_broad_handlers(path) == []
