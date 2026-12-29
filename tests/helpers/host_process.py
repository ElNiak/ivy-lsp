"""A real MCP server over HTTP in a process of its own, for a test to stop or end."""

from __future__ import annotations

import contextlib
import signal
import subprocess
import sys
from collections.abc import Iterator

#: One tool, ``ivy_verify``, which says when it starts and replies after *timeout*
#: seconds, the one argument of its own that the engine's tool has too.
_HOST = """
import asyncio, socket
import uvicorn
from mcp.server.fastmcp import FastMCP

app = FastMCP("host")

@app.tool()
async def ivy_verify(timeout: float) -> str:
    print("started", flush=True)
    await asyncio.sleep(timeout)
    return "done"

listening = socket.create_server(("127.0.0.1", 0))
print(listening.getsockname()[1], flush=True)
config = uvicorn.Config(app.streamable_http_app(), log_level="error")
uvicorn.Server(config).run(sockets=[listening])
"""


class HostProcess:
    """The process, and what a test does to it.

    Attributes:
        port: The port it serves on.
    """

    def __init__(self, process: subprocess.Popen[str]) -> None:
        """Read the port that *process* prints first.

        Args:
            process: The started process.
        """
        self._process = process
        assert process.stdout is not None
        self._said = process.stdout
        self.port = int(self._said.readline())

    def wait_until_the_tool_runs(self) -> None:
        """Block until a call of the tool has started."""
        assert self._said.readline() == "started\n"

    def end(self) -> None:
        """End the process at once, as the system does to one it must stop."""
        self._process.kill()
        self._process.wait(10)

    def stand_still(self) -> None:
        """Stop the process without ending it: it answers nothing."""
        self._process.send_signal(signal.SIGSTOP)

    def go_on(self) -> None:
        """Let a process that stands still run again."""
        self._process.send_signal(signal.SIGCONT)


@contextlib.contextmanager
def host_process() -> Iterator[HostProcess]:
    """Start the host, and end it with the block.

    Yields:
        The host, which serves.
    """
    with subprocess.Popen(
        [sys.executable, "-c", _HOST],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    ) as process:
        try:
            yield HostProcess(process)
        finally:
            process.kill()
