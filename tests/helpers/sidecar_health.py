"""``/health`` answers for sidecar hosts that do not run.

The sidecar client asks a host for its ``/health`` through an opener of the
standard library. A test says what each port answers, and the client's own
reading of the answer, its timeouts and its refusals stays under test.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Callable, Container
from typing import Any
from urllib.parse import urlsplit

import pytest

from tests.helpers.fake_urlopen import URLOPEN, FakeResponse


def serve_health(
    monkeypatch: pytest.MonkeyPatch,
    answer: Callable[[int], dict | None],
    *,
    real_ports: Container[int] = (),
) -> None:
    """Answer every ``/health`` request from *answer* until the test ends.

    Every other address refuses the connection, whichever opener asks it.

    Args:
        monkeypatch: The test's own; it puts the openers back.
        answer: Given a port, the body its host answers, or ``None`` when
            nothing listens there. It may raise ``TimeoutError``, as a busy
            host's port does. It runs in the client's worker thread.
        real_ports: Ports asked over the network after all; read at each request.
    """
    real_open = urllib.request.OpenerDirector.open

    def _open(opener: Any, request: urllib.request.Request, *args: Any, **named: Any):
        url = urlsplit(getattr(request, "full_url", request))
        if url.port in real_ports:
            return real_open(opener, request, *args, **named)
        body = answer(url.port) if url.path == "/health" else None
        if body is None:
            raise urllib.error.URLError(ConnectionRefusedError("Connection refused"))
        return FakeResponse(json.dumps(body).encode("utf-8"))

    monkeypatch.setattr(URLOPEN, _open)
