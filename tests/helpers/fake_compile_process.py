"""A compile's process and pipe that end at once with what the test chose."""

from __future__ import annotations


class FakeProcess:
    """``multiprocessing.Process`` stand-in; ``start_error`` makes start() raise."""

    start_error: BaseException | None = None

    def __init__(self, *args, **kwargs):
        self.pid = None

    def start(self):
        if self.start_error is not None:
            raise self.start_error
        self.pid = 2**30  # no process has it, so no signal goes out

    def kill(self):
        pass

    terminate = kill

    def join(self, timeout=None):
        pass

    def is_alive(self):
        return False


class FakeConn:
    """Pipe end: ``poll`` answers *ready*; ``recv`` returns or raises *payload*."""

    def __init__(self, ready=True, payload=None):
        self._ready = ready
        self._payload = payload

    def poll(self, timeout):
        # poll(0) is the drain after a kill: nothing is left to read.
        return self._ready and timeout != 0

    def recv(self):
        if isinstance(self._payload, BaseException):
            raise self._payload
        return self._payload

    def close(self):
        pass
