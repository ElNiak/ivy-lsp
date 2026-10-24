"""A Language Server that ends cleanly leaves by ``os._exit``, not the interpreter's exit.

When the client sends ``exit``, or closes stdin (how Claude Code ends almost
every real server), pygls returns from ``start_io()``. Left to the interpreter,
the exit then walks the whole heap, which takes minutes on a large workspace.
So ``main()`` runs one cleanup itself -- the cleanup actions, the staging
directories, one last log line naming how the server ended, a bounded flush
and close of every logging handler -- and ends with ``os._exit(0)``.

The child-process tests run the real ``ivy_lsp.__main__.main()`` through the
harness in ``test_signal_handler``. An ``atexit`` marker the child registers
before ``main()`` tells which exit ran: it exists only after the interpreter's.
The in-process tests never call the real ``kill_all_registered`` or
``kill_multiprocessing_children`` (they SIGKILL process groups other tests
own) and never close a handler pytest owns.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time

import pytest

from tests.test_signal_handler import _Exited, _OsProxy, _read, run_lsp_child

pytestmark = pytest.mark.unit


def _framed(message: dict) -> bytes:
    """One LSP base-protocol frame holding *message*."""
    body = json.dumps(message).encode()
    return b"Content-Length: %d\r\n\r\n" % len(body) + body


_EXIT_FRAME = _framed({"jsonrpc": "2.0", "method": "exit"})


def _last_line(files) -> str:
    lines = _read(files["log"]).splitlines()
    return lines[-1] if lines else ""


def _last_line_pattern(how: str, pid: str = r"\d+") -> str:
    """The last line's milestone text, its cleanup time and its JSON data."""
    return (
        r"\[MIL:shutdown\] Server ended cleanly "
        rf"\({re.escape(how)}, PID={pid}\); exit code 0 after (\d+) ms of cleanup"
        r" \| (\{.*\})"
    )


def _assert_last_line_data(match: re.Match, how: str) -> None:
    data = json.loads(match.group(2))
    assert data["path"] == how
    assert data["exit_code"] == 0
    assert data["cleanup_ms"] == int(match.group(1))


def _assert_clean_end(returncode, files, pid, how: str) -> None:
    """The child exited 0 by ``os._exit`` after writing its last line."""
    stderr = _read(files["stderr"])
    assert returncode == 0, stderr
    assert not files["atexit_marker"].exists(), (
        "the interpreter's exit ran (atexit fired); stderr:\n" + stderr
    )
    match = re.fullmatch(
        r".* ivy_lsp INFO: " + _last_line_pattern(how, str(pid)), _last_line(files)
    )
    assert match, _read(files["log"])
    _assert_last_line_data(match, how)
    assert "Log handlers left open" not in stderr


class TestCleanEndInAChild:
    def test_start_io_returning_ends_by_os_exit_after_the_last_line(self, tmp_path):
        returncode, files, pid = run_lsp_child(
            tmp_path, hold="return", atexit_marker=True
        )

        _assert_clean_end(returncode, files, pid, "end of input")

    def test_real_pygls_at_end_of_input_ends_by_os_exit(self, tmp_path):
        """No ``initialize``, no ``shutdown``: stdin is at end of input at once."""
        returncode, files, pid = run_lsp_child(
            tmp_path, hold="serve", atexit_marker=True
        )

        _assert_clean_end(returncode, files, pid, "end of input")

    def test_real_pygls_exit_notification_ends_by_os_exit(self, tmp_path):
        """A bare ``exit``, stdin kept open: the notification ends the server.

        pygls 2.1.1 handles ``exit`` before ``initialize`` and without a
        ``shutdown`` (its own code would be 1; ``start_io`` swallows it).
        """
        returncode, files, pid = run_lsp_child(
            tmp_path, hold="serve", atexit_marker=True, stdin_bytes=_EXIT_FRAME
        )

        _assert_clean_end(returncode, files, pid, "the exit notification")


class TestCleanEndLeavesNoFiles:
    """PINS: these pass before the change too, because atexit removed the files.

    They hold the removals in place now that the clean end skips atexit.
    """

    @pytest.mark.parametrize("hold", ["return", "serve"])
    def test_staging_pid_port_and_session_slot_are_gone(self, tmp_path, hold):
        returncode, files, _pid = run_lsp_child(
            tmp_path, hold=hold, staging=True, session_slot=True
        )

        assert returncode == 0, _read(files["stderr"])
        staging_dir = files["staging_record"].read_text()
        assert staging_dir.startswith(str(tmp_path / "child" / "tmp"))
        assert not os.path.exists(staging_dir)
        assert not files["pid_file"].exists()
        assert not files["port_file"].exists()
        assert not files["session_slot"].exists()

    def test_a_handler_on_a_non_root_logger_is_closed(self, tmp_path):
        """The close walks every handler, not only the root logger's."""
        returncode, files, _pid = run_lsp_child(
            tmp_path, hold="return", closing_marker=True
        )

        assert returncode == 0, _read(files["stderr"])
        assert files["closing_marker"].exists()


class _RecordingHandler(logging.Handler):
    """A handler that records what reaches it, flushes and closes, in *calls*."""

    def __init__(self, calls: list, name: str) -> None:
        super().__init__(level=logging.DEBUG)
        self.calls = calls
        self.label = name
        self.closed = False

    def emit(self, record: logging.LogRecord) -> None:
        self.calls.append((self.label, record.getMessage()))

    def flush(self) -> None:
        self.calls.append((self.label, "flush"))

    def close(self) -> None:
        self.closed = True
        self.calls.append((self.label, "close"))
        super().close()


@pytest.fixture
def stubbed_exit(monkeypatch):
    """``os._exit`` raises ``_Exited``; the two process killers only record."""
    import ivy_lsp.__main__ as entry

    calls: list = []

    def _exit(code):
        raise _Exited(code)

    monkeypatch.setattr(entry, "kill_all_registered", lambda: calls.append("kill"))
    monkeypatch.setattr(
        entry, "kill_multiprocessing_children", lambda: calls.append("children")
    )
    monkeypatch.setattr(entry, "os", _OsProxy(_exit=_exit))
    return calls


@pytest.fixture
def recorded_ivy_lsp_log(stubbed_exit):
    """A handler on the ``ivy_lsp`` logger, at INFO, that records into the calls."""
    log = logging.getLogger("ivy_lsp")
    handler = _RecordingHandler(stubbed_exit, "log")
    old_level = log.level
    log.setLevel(logging.INFO)
    log.addHandler(handler)
    try:
        yield handler
    finally:
        log.removeHandler(handler)
        log.setLevel(old_level)


def _recording_close(calls: list):
    """A stand-in for the handler close: records "flush", closes nothing."""
    import ivy_lsp.__main__ as entry

    def _close():
        calls.append("flush")
        return entry.HandlerCloseResult(skipped=[], failed=[])

    return _close


@pytest.mark.usefixtures("recorded_ivy_lsp_log")
class TestCleanEndInProcess:
    def test_runs_kill_children_actions_drain_last_line_flush_then_exits_0(
        self, stubbed_exit
    ):
        import ivy_lsp.__main__ as entry
        from ivy_lsp.lsp.lsp_log_handler import LspLogHandler

        calls = stubbed_exit

        class _SpyLspLogHandler(LspLogHandler):
            def emit(self, record):
                calls.append(("lsp", record.getMessage()))

        lsp_handler = _SpyLspLogHandler(server=None)
        root = logging.getLogger()
        # The clean end removes every LspLogHandler, including one another
        # test left; the whole list is put back afterwards.
        saved = list(root.handlers)
        root.addHandler(lsp_handler)
        try:
            with pytest.raises(_Exited) as exited:
                entry.end_cleanly(
                    [lambda: calls.append("first"), lambda: calls.append("second")],
                    exit_notified=True,
                    drain_staging=lambda: calls.append("drain"),
                    close_handlers=_recording_close(calls),
                )
            removed = lsp_handler not in root.handlers
        finally:
            root.handlers[:] = saved

        assert exited.value.code == 0
        assert removed, "the LSP notification handler is still on the root logger"
        assert calls[:5] == ["kill", "children", "first", "second", "drain"]
        assert len(calls) == 7, calls
        label, message = calls[5]
        assert label == "log"
        match = re.fullmatch(_last_line_pattern("the exit notification"), message)
        assert match, message
        _assert_last_line_data(match, "the exit notification")
        assert calls[6] == "flush"

    def test_a_raising_action_still_reaches_os_exit_0(self, stubbed_exit):
        """The cleanup ends at the raising action: no drain, no last line."""
        import ivy_lsp.__main__ as entry

        calls = stubbed_exit

        def _failing_action():
            calls.append("action")
            raise ValueError("cleanup action failed")

        with pytest.raises(_Exited) as exited:
            entry.end_cleanly(
                [_failing_action, lambda: calls.append("after")],
                exit_notified=False,
                drain_staging=lambda: calls.append("drain"),
                close_handlers=_recording_close(calls),
            )

        assert exited.value.code == 0
        assert calls == ["kill", "children", "action"]


class _HeldLock:
    """Holds *handler*'s lock on another thread until released (at most 10 s)."""

    def __init__(self, handler: logging.Handler) -> None:
        self._handler = handler
        self._taken = threading.Event()
        self._release = threading.Event()
        self._thread = threading.Thread(target=self._hold, daemon=True)

    def _hold(self) -> None:
        with self._handler.lock:
            self._taken.set()
            self._release.wait(timeout=10)

    def __enter__(self) -> "_HeldLock":
        self._thread.start()
        assert self._taken.wait(timeout=5)
        return self

    def __exit__(self, *_exc) -> None:
        self._release.set()
        self._thread.join(timeout=5)


class TestBoundedHandlerClose:
    @pytest.mark.timeout(30)
    def test_a_handler_whose_lock_is_held_is_skipped_within_the_bound(self):
        import ivy_lsp.__main__ as entry

        calls: list = []
        stuck = _RecordingHandler(calls, "stuck")
        free = _RecordingHandler(calls, "free")

        with _HeldLock(stuck):
            started = time.monotonic()
            result = entry.close_log_handlers([stuck, free], lock_timeout_s=0.2)
            elapsed = time.monotonic() - started

        assert result.skipped == [stuck]
        assert result.failed == []
        assert elapsed < 2.0
        assert not stuck.closed
        assert free.closed
        assert calls == [("free", "flush"), ("free", "close")]

    def test_a_handler_whose_close_fails_is_reported_and_the_rest_are_closed(self):
        import ivy_lsp.__main__ as entry

        calls: list = []

        class _FailingClose(_RecordingHandler):
            def close(self):
                super().close()
                raise OSError("stream already closed")

        failing = _FailingClose(calls, "failing")
        after = _RecordingHandler(calls, "after")

        result = entry.close_log_handlers([failing, after])

        assert result.skipped == []
        assert result.failed == [failing]
        assert after.closed

    def test_a_handler_that_does_not_flush_on_close_is_closed_unflushed(self):
        """As ``logging.shutdown``: ``flushOnClose = False`` skips the flush."""
        import ivy_lsp.__main__ as entry

        calls: list = []
        handler = _RecordingHandler(calls, "no-flush")
        handler.flushOnClose = False

        result = entry.close_log_handlers([handler])

        assert result.skipped == [] and result.failed == []
        assert calls == [("no-flush", "close")]

    @pytest.mark.timeout(30)
    def test_the_clean_end_reaches_os_exit_0_past_a_held_handler_lock(
        self, stubbed_exit, capfd
    ):
        """The default bound (at most 1 s per handler), through ``end_cleanly``."""
        import functools

        import ivy_lsp.__main__ as entry

        calls = stubbed_exit
        stuck = _RecordingHandler(calls, "stuck")
        free = _RecordingHandler(calls, "free")

        with _HeldLock(stuck):
            started = time.monotonic()
            with pytest.raises(_Exited) as exited:
                entry.end_cleanly(
                    [],
                    exit_notified=False,
                    drain_staging=lambda: calls.append("drain"),
                    close_handlers=functools.partial(
                        entry.close_log_handlers, [stuck, free]
                    ),
                )
            elapsed = time.monotonic() - started

        assert exited.value.code == 0
        assert elapsed < 5.0
        assert not stuck.closed
        assert free.closed
        assert calls[-2:] == [("free", "flush"), ("free", "close")]
        # One line on fd 2 names the handler left open.
        assert capfd.readouterr().err == (
            "[SHUTDOWN] Log handlers left open at the clean end: "
            "lock not taken: _RecordingHandler; close failed: none\n"
        )
