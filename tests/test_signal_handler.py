"""One fast signal handler for SIGINT, SIGTERM and SIGHUP (engine-landing ticket 05).

In April a SIGTERM landed while the SIGINT teardown was inside
``sys.stderr.write``; the handler's own ``sys.stderr.write`` then raised
``RuntimeError: reentrant call`` and the process stayed alive until SIGKILL.
SIGINT had no handler at all, so a ``kill -INT`` died by ``KeyboardInterrupt``
with no cleanup of its own.

One handler serves all three signals. It writes a line tagged with the signal's name
with ``os.write(2, ...)`` and hands over to the cleanup whatever that write
raises. The cleanup's order, and an action that raises in it, are in
``tests/test_clean_end.py``: both ways out share it.

Every test runs the real ``ivy_lsp.__main__.main()`` in a child, with the sidecar
and the LSP stdio loop faked, and signals it: a handler registered here would
replace pytest's own.
"""

from __future__ import annotations

import signal

import pytest

from tests.helpers.entry_point import read_or_unreadable as _read
from tests.helpers.entry_point import run_lsp_child

pytestmark = pytest.mark.unit


def _tagged_line(sig: signal.Signals, pid: int) -> str:
    return (
        f"[{sig.name}] Server received signal {int(sig)} "
        f"(PID={pid}). Shutting down.\n"
    )


def _tagged_lines(stderr: str) -> list[str]:
    """The lines of *stderr* that carry a signal's tag."""
    return [
        line
        for line in stderr.splitlines(keepends=True)
        if line.startswith(("[SIGINT]", "[SIGTERM]", "[SIGHUP]"))
    ]


class TestSignalledChild:
    @pytest.mark.parametrize(
        "sig, code",
        [(signal.SIGINT, 130), (signal.SIGTERM, 143), (signal.SIGHUP, 129)],
        ids=["SIGINT", "SIGTERM", "SIGHUP"],
    )
    def test_exits_with_the_tagged_line_and_removes_pid_and_port_files(
        self, tmp_path, sig, code
    ):
        returncode, files, pid = run_lsp_child(tmp_path, hold="loop", sig=sig)

        stderr = _read(files["stderr"])
        assert returncode == code, stderr
        assert _tagged_lines(stderr) == [_tagged_line(sig, pid)]
        assert not files["pid_file"].exists()
        assert not files["port_file"].exists()

    def test_a_server_started_under_nohup_outlives_the_terminal(self, tmp_path):
        """Whoever started it so asked for that."""
        returncode, files, pid = run_lsp_child(
            tmp_path, hold="loop", sig=signal.SIGTERM, nohup=True
        )

        stderr = _read(files["stderr"])
        assert returncode == 143, stderr
        assert _tagged_lines(stderr) == [_tagged_line(signal.SIGTERM, pid)]

    def test_sigint_exits_even_when_sys_stderr_raises(self, tmp_path):
        returncode, files, pid = run_lsp_child(
            tmp_path, hold="raising_stderr", sig=signal.SIGINT
        )

        stderr = _read(files["stderr"])
        assert returncode == 130, stderr
        assert _tagged_lines(stderr) == [_tagged_line(signal.SIGINT, pid)]

    def test_exits_when_the_write_raises_reentrant_call(self, tmp_path):
        """The April failure: the write raises, the handler still exits."""
        returncode, files, _pid = run_lsp_child(
            tmp_path, hold="raising_write", sig=signal.SIGINT
        )

        assert returncode == 130, _read(files["stderr"])
        assert not files["pid_file"].exists()
