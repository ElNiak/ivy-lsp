"""An editor of the test's own, for a real Language Server in a child process."""

from __future__ import annotations

import json
import queue
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from tests.helpers.entry_point import framed

WITHIN_S = 60.0


class Editor:
    """A client of a Language Server in a child process, over its stdin and stdout.

    Args:
        command: What starts the server.
        env: The server's environment, which names its log file.
        root: The workspace root.
        tmp_path: Where the server's standard error goes.
        cwd: The folder it is started in; *root* when omitted.
    """

    def __init__(
        self,
        command: list[str],
        env: dict[str, str],
        root: Path,
        tmp_path: Path,
        cwd: Path | None = None,
    ) -> None:
        self.log = Path(env["IVY_LSP_LOG_FILE"])
        with open(tmp_path / "stderr.txt", "wb") as errors:
            self.server = subprocess.Popen(
                command,
                cwd=cwd or root,
                env=env | {"IVY_WORKSPACE_ROOT": str(root)},
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=errors,
            )
        self._said: queue.Queue[dict | None] = queue.Queue()
        self._last_id = 0
        self.notified: list[dict] = []
        threading.Thread(target=self._listen, daemon=True).start()

    def _listen(self) -> None:
        stream = self.server.stdout
        while header := stream.readline():
            length = int(header.split(b":")[1])
            while stream.readline().strip():
                pass
            self._said.put(json.loads(stream.read(length)))
        self._said.put(None)

    def _next(self, deadline: float) -> dict:
        try:
            message = self._said.get(timeout=max(0.0, deadline - time.monotonic()))
        except queue.Empty:
            message = None
        if message is None:
            pytest.fail(f"the server says nothing more; log:\n{self.log.read_text()}")
        if "method" in message and "id" in message:
            # A request of the server: nothing here has more to say than null.
            answer = {"jsonrpc": "2.0", "id": message["id"], "result": None}
            self._send(answer)
        elif "method" in message:
            self.notified.append(message)
        return message

    def _send(self, message: dict) -> None:
        self.server.stdin.write(framed(message))
        self.server.stdin.flush()

    def notify(self, method: str, params: Any) -> None:
        self._send({"jsonrpc": "2.0", "method": method, "params": params})

    def ask(self, method: str, params: Any) -> Any:
        self._last_id += 1
        message = {"jsonrpc": "2.0", "id": self._last_id, "method": method}
        self._send(message | {"params": params})
        deadline = time.monotonic() + WITHIN_S
        while True:
            reply = self._next(deadline)
            if "method" not in reply and reply.get("id") == self._last_id:
                assert "error" not in reply, reply
                return reply["result"]

    def wait_for(self, method: str, saying: str = "", **expected: Any) -> dict:
        """Wait for a notification whose parameters hold *expected* and say *saying*."""
        deadline = time.monotonic() + WITHIN_S
        seen = 0
        while True:
            for message in self.notified[seen:]:
                params = message.get("params") or {}
                if (
                    message["method"] == method
                    and expected.items() <= params.items()
                    and saying in json.dumps(params)
                ):
                    return params
            seen = len(self.notified)
            self._next(deadline)

    def open(self, root: Path, model: Path) -> None:
        """Start the session on the workspace *root* and open the file *model*."""
        self.ask(
            "initialize",
            {
                "processId": None,
                "rootUri": root.resolve().as_uri(),
                "capabilities": {},
            },
        )
        self.notify("initialized", {})
        document = {"languageId": "ivy", "version": 1, "text": model.read_text()}
        self.notify(
            "textDocument/didOpen",
            {"textDocument": document | {"uri": model.resolve().as_uri()}},
        )

    def wait_for_a_log_line(self, *saying: str) -> str:
        """Wait until a line of the server's log holds each text of *saying*."""
        deadline = time.monotonic() + WITHIN_S
        while time.monotonic() < deadline:
            log = self.log.read_text(errors="replace") if self.log.exists() else ""
            for line in log.splitlines():
                if all(text in line for text in saying):
                    return line
            time.sleep(0.2)
        pytest.fail(f"no log line says {saying}; log:\n{log}")

    def close(self) -> None:
        self.server.kill()
        self.server.wait()
        self.server.stdin.close()
        self.server.stdout.close()
