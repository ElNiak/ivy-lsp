"""A real MCP server over HTTP in a thread, as the Language Server's sidecar is one."""

from __future__ import annotations

import asyncio
import contextlib
import socket
import threading
from collections.abc import AsyncIterator
from typing import Any


@contextlib.asynccontextmanager
async def served(app: Any) -> AsyncIterator[int]:
    """Serve *app* on a free local port, with an event loop of its own.

    Args:
        app: The ``FastMCP`` application.

    Yields:
        The port.
    """
    import uvicorn

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server = uvicorn.Server(
        uvicorn.Config(
            app.streamable_http_app(),
            host="127.0.0.1",
            port=port,
            log_level="error",
            # Without it, Config closes every logging handler of this process.
            log_config=None,
        )
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        for _ in range(200):
            if server.started:
                break
            await asyncio.sleep(0.05)
        assert server.started, "the server did not start"
        yield port
    finally:
        server.should_exit = True
        await asyncio.to_thread(thread.join, 10)
    assert not thread.is_alive(), "the server did not stop"
