"""The engine's entry point, run in a child process or called in the test's own.

``run_lsp_child`` runs the real ``ivy_lsp.__main__.main()`` in a child until it
exits. The sidecar is faked there, and so is the blocking call of the chosen mode
unless the child is to serve. ``Exited`` and ``OsProxy`` let a test call the entry
point's exit path in its own process, and ``end_in_this_process`` calls it.
"""

from __future__ import annotations

import json
import logging
import os
import signal
import subprocess
import sys
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import pytest

from tests.helpers.mcp_child import ivy_lsp_root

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
# writes a ready marker and then returns or sleeps until signalled. The marker
# holds what the PID file held at that moment. With
# ``hold="serve"`` the real ``start_io`` runs pygls on the child's stdin,
# after the ready marker. When asked, it also prepares one flat staging
# directory under its own ``TMPDIR`` and records its path, and registers an
# ``atexit`` marker just before ``main()``: the marker exists after exit only
# when the interpreter's own exit ran.
_CHILD_SCRIPT = r"""
import json
import os
import signal
import sys
import threading
import time

cfg = json.loads(sys.argv[1])


class _RaisingStream:
    def write(self, *_args, **_kwargs):
        raise RuntimeError("reentrant call")

    def flush(self):
        raise RuntimeError("reentrant call")


def _raising_write(_fd, _data):
    raise RuntimeError("reentrant call")


def _mark_ready():
    try:
        with open(cfg["pid_file"]) as fh:
            held = fh.read()
    except OSError:
        held = ""
    with open(cfg["ready"], "w") as fh:
        fh.write(held)


def _hold(*_args, **_kwargs):
    _mark_ready()
    if cfg["hold"] == "return":
        return None
    if cfg["hold"] == "raising_stderr":
        sys.stderr = _RaisingStream()
    if cfg["hold"] == "raising_write":
        os.write = _raising_write
    while True:
        time.sleep(0.2)


# Not what the test run itself was started with: a child inherits that a hang-up is
# ignored, as nohup asks.
signal.signal(signal.SIGHUP, signal.SIG_IGN if cfg["nohup"] else signal.SIG_DFL)

import ivy_lsp.mcp.sidecar as sidecar


def _fake_start_mcp_http_thread(lsp_server):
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
        _mark_ready()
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


def read_or_unreadable(path) -> str:
    """Read a file a child wrote, for an assertion or its failure message.

    Args:
        path: The file, a ``Path``.

    Returns:
        Its text, or ``<unreadable>`` when it cannot be read.
    """
    try:
        return path.read_text(errors="replace")
    except OSError:
        return "<unreadable>"


def framed(message: Mapping[str, Any]) -> bytes:
    """Frame *message* as the LSP base protocol does.

    Args:
        message: The JSON-RPC message.

    Returns:
        Its header and its body, as a client writes them.
    """
    body = json.dumps(message).encode()
    return b"Content-Length: %d\r\n\r\n" % len(body) + body


def replies_of(files) -> dict[int, dict]:
    """Read the replies the child has written to its stdout so far.

    Args:
        files: The paths ``run_lsp_child`` returned.

    Returns:
        Each whole reply, by the id of its request. Notifications, and a message
        still being written, are left out.
    """
    found: dict[int, dict] = {}
    rest = files["stdout"].read_bytes()
    while b"\r\n\r\n" in rest:
        header, rest = rest.split(b"\r\n\r\n", 1)
        fields = dict(line.split(b": ", 1) for line in header.split(b"\r\n"))
        length = int(fields[b"Content-Length"])
        if len(rest) < length:
            break
        message = json.loads(rest[:length])
        rest = rest[length:]
        if "id" in message and "method" not in message:
            found[message["id"]] = message
    return found


# The PID a launcher leaves in the file, of a process that is running: this one.
_LIVE_PID = str(os.getpid())


def run_lsp_child(
    tmp_path,
    *,
    hold,
    sig=None,
    nohup=False,
    delegator=False,
    spy=False,
    session_slot=False,
    atexit_marker=False,
    staging=False,
    stdin_bytes=None,
    until_reply_to: int | None = None,
    closing_marker=False,
    pid_text: str | None = _LIVE_PID,
    env: Mapping[str, str | None] | None = None,
):
    """Run the real ``ivy_lsp.__main__.main()`` in a child until it exits.

    Args:
        tmp_path: Directory for every file the child reads or writes.
        hold: What the faked blocking call does after writing the ready
            marker: ``"return"``, ``"loop"`` (sleep until signalled),
            ``"raising_stderr"`` (replace ``sys.stderr`` with an object whose
            ``write``/``flush`` raise ``RuntimeError``, then loop) or
            ``"raising_write"`` (have ``os.write`` raise it, then loop). ``"serve"``
            fakes nothing: the real ``start_io`` runs pygls on the child's
            stdin once the ready marker is written.
        sig: Signal sent once the child is ready; None lets it exit alone.
        nohup: Start the child as ``nohup`` does, with hang-ups ignored, and send it
            one before *sig*. Otherwise a hang-up ends it, as every new program.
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
        until_reply_to: The id of a request in *stdin_bytes*; *sig* waits for the
            child's reply to it. ``replies_of`` reads the replies.
        closing_marker: Have the child attach, to a logger that is not the
            root, a handler whose ``close()`` writes ``files["closing_marker"]``.
        pid_text: What the PID file holds before the child starts, a running
            process's PID when omitted; None starts the child without the file.
        env: Variables that replace the child's own, applied last; one whose
            value is None is removed.

    Returns:
        ``(returncode, files, pid)``; ``files`` maps ``port_file``,
        ``session_slot``, ``pid_file``, ``spy``, ``stdout``, ``stderr``, ``log``,
        ``atexit_marker``, ``staging_record`` and ``closing_marker`` to their
        paths, and ``ready`` to a file that holds the PID file's text as it was
        once the server was up.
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
    # Pre-written, as the launcher does.
    if pid_text is not None:
        files["pid_file"].write_text(pid_text)
    argv = ["ivy_lsp"]
    if delegator:
        argv += ["--mcp", "--workspace", str(workspace)]
    cfg = {
        "hold": hold,
        "nohup": nohup,
        "delegator": delegator,
        "argv": argv,
        "port": CHILD_PORT,
        "ready": str(files["ready"]),
        "pid_file": str(files["pid_file"]),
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
    child_env = {
        key: value
        for key, value in os.environ.items()
        # A plugin option inherited from a live session would steer the
        # child engine.
        if not key.startswith(("COV_CORE_", "COVERAGE_", "CLAUDE_PLUGIN_OPTION_"))
    }
    child_env.update(
        {
            "IVY_LSP_LOG_FILE": str(files["log"]),
            # A level above INFO drops the clean end's last line from the log,
            # as it drops every startup milestone.
            "IVY_LSP_LOG_LEVEL": "INFO",
            "IVY_OBSERVABILITY_DIR": str(run_dir / "obs"),
            "IVY_PID_FILE": str(files["pid_file"]),
            "IVY_WORKSPACE_ROOT": str(workspace),
            "IVY_SESSION_ID": f"lsp-child-test-{uuid.uuid4().hex}",
            "PYTHONPATH": os.pathsep.join(
                p for p in (ivy_lsp_root(), child_env.get("PYTHONPATH")) if p
            ),
        }
    )
    if staging:
        # The child's staging directory, and its stale-directory sweep, stay
        # inside run_dir.
        child_tmp = run_dir / "tmp"
        child_tmp.mkdir()
        child_env["TMPDIR"] = str(child_tmp)
    for name, value in (env or {}).items():
        if value is None:
            child_env.pop(name, None)
        else:
            child_env[name] = value
    with open(files["stdout"], "wb") as out, open(files["stderr"], "wb") as err:
        proc = subprocess.Popen(
            [sys.executable, "-c", _CHILD_SCRIPT, json.dumps(cfg)],
            cwd=str(run_dir),
            env=child_env,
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
                    f"stderr:\n{read_or_unreadable(files['stderr'])}"
                )
            if time.monotonic() > deadline:
                pytest.fail(
                    f"child not ready after {_READY_TIMEOUT_S}s; "
                    f"stderr:\n{read_or_unreadable(files['stderr'])}"
                )
            time.sleep(0.05)
        if stdin_bytes is not None:
            proc.stdin.write(stdin_bytes)
            proc.stdin.flush()
        deadline = time.monotonic() + _READY_TIMEOUT_S
        while until_reply_to is not None and until_reply_to not in replies_of(files):
            if proc.poll() is not None or time.monotonic() > deadline:
                pytest.fail(
                    f"no reply to request {until_reply_to}; "
                    f"log:\n{read_or_unreadable(files['log'])}"
                )
            time.sleep(0.05)
        if nohup:
            proc.send_signal(signal.SIGHUP)
        if sig is not None:
            proc.send_signal(sig)
        try:
            returncode = proc.wait(timeout=_EXIT_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            pytest.fail(
                f"child still alive {_EXIT_TIMEOUT_S}s after "
                f"{'exit' if sig is None else signal.Signals(sig).name}; "
                f"stderr:\n{read_or_unreadable(files['stderr'])}"
            )
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        if proc.stdin is not None:
            proc.stdin.close()
    return returncode, files, proc.pid


def spy_calls(files) -> list:
    """Read the argument lists the child's ``_remove_port_file`` spy recorded.

    Args:
        files: The paths ``run_lsp_child`` returned.

    Returns:
        One list of arguments per call, in call order.
    """
    if not files["spy"].exists():
        return []
    return [json.loads(line) for line in files["spy"].read_text().splitlines()]


class Exited(Exception):
    """Stands in for ``os._exit``: raised where the real call never returns."""

    def __init__(self, code: int) -> None:
        super().__init__(code)
        self.code = code


class OsProxy:
    """The real ``os`` module, except for the attributes passed in.

    Installed as ``ivy_lsp.__main__.os`` so a test can make ``os.write`` or
    ``os._exit`` raise there without patching them for pytest itself.
    """

    def __init__(self, **overrides) -> None:
        self.__dict__.update(overrides)

    def __getattr__(self, name):
        """Give the real ``os`` name for whatever was not overridden."""
        return getattr(os, name)


def end_in_this_process(actions: Sequence[Callable[[], Any]] = ()) -> int:
    """Run the entry point's clean end here and return the exit code it reaches.

    The staging drain and the handler close are left out: both would reach what
    pytest and other tests own. The root logger gets back any handler removed.

    Args:
        actions: The cleanup actions, as the server hands them over.

    Returns:
        The code given to ``os._exit``. The caller has replaced that call with one
        that raises ``Exited``, and both process killers of ``ivy_lsp.__main__``.
    """
    import ivy_lsp.__main__ as entry

    root = logging.getLogger()
    handlers = list(root.handlers)
    try:
        with pytest.raises(Exited) as exited:
            entry.end_cleanly(
                list(actions),
                exit_notified=False,
                drain_staging=lambda: None,
                close_handlers=lambda: entry.HandlerCloseResult(skipped=[], failed=[]),
            )
    finally:
        root.handlers[:] = handlers
    return exited.value.code
