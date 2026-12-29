"""A cancel leaves after its request, and is held for no longer than that needs.

The HTTP client of a delegated call holds a cancel until the host has begun its reply to
the request that the cancel names, or until that request ends without one.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
from collections import defaultdict

import httpx
import pytest

from ivy_lsp.mcp.reply_connection import reply_reporting_client

pytestmark = pytest.mark.unit

#: What a cancel that nothing holds has more than enough of.
_SOON = 2.0


class _Host:
    """An HTTP host that begins a reply when a test says so.

    Attributes:
        read: The messages it has read, in their order.
        go: By a request's id, the event its reply waits for.
        hangs_up: Close the connection of a request in place of a reply.
    """

    def __init__(self) -> None:
        self.read: list[dict] = []
        self.go: dict[str | int, asyncio.Event] = defaultdict(asyncio.Event)
        self.hangs_up = False
        self.url = ""

    async def answer(self, reader, writer) -> None:
        """Read one message, and answer it when it may be answered."""
        head = await reader.readuntil(b"\r\n\r\n")
        size = int(re.search(rb"content-length: (\d+)", head.lower())[1])
        message = json.loads(await reader.readexactly(size))
        self.read.append(message)
        if "id" in message:
            await self.go[message["id"]].wait()
        if "id" not in message or not self.hangs_up:
            writer.write(b"HTTP/1.1 200 OK\r\ncontent-length: 0\r\n\r\n")
        writer.close()

    def cancels(self) -> list[dict]:
        """Return the cancels it has read."""
        return [m for m in self.read if m.get("method") == "notifications/cancelled"]


@pytest.fixture
async def host():
    host = _Host()
    server = await asyncio.start_server(host.answer, "127.0.0.1", 0)
    host.url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/"
    async with server:
        yield host
        for event in host.go.values():
            event.set()


@contextlib.asynccontextmanager
async def _sent(client, host, *names):
    """Send a request under each of *names*, and yield their tasks once all are read."""
    tasks = [
        asyncio.create_task(client.post(host.url, json={"id": name, "method": "work"}))
        for name in names
    ]
    async with asyncio.timeout(_SOON):
        while len(host.read) < len(names):
            await asyncio.sleep(0.01)
    try:
        yield tasks
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.wait(tasks)


def _cancel(client, host, **params) -> asyncio.Task:
    message = {"method": "notifications/cancelled", "params": params}
    return asyncio.create_task(client.post(host.url, json=message))


async def _is_held(cancel, host) -> bool:
    done, _ = await asyncio.wait({cancel}, timeout=0.3)
    return not done and host.cancels() == []


@pytest.mark.parametrize(
    ("named", "other"), [(1, 2), ("1", 1), (1, "1"), ("a", "b")], ids=repr
)
async def test_a_cancel_waits_for_the_reply_to_its_own_request(named, other, host):
    async with (
        reply_reporting_client() as client,
        _sent(client, host, named, other),
    ):
        cancel = _cancel(client, host, requestId=named)
        host.go[other].set()
        assert await _is_held(cancel, host)

        host.go[named].set()
        await asyncio.wait_for(cancel, _SOON)
    assert [message["params"]["requestId"] for message in host.cancels()] == [named]


async def test_a_request_that_fails_lets_its_cancel_go(host):
    host.hangs_up = True
    async with reply_reporting_client() as client, _sent(client, host, 1) as (request,):
        cancel = _cancel(client, host, requestId=1)
        assert await _is_held(cancel, host)

        host.go[1].set()
        await asyncio.wait_for(cancel, _SOON)
        with pytest.raises(httpx.TransportError):
            await request
    assert len(host.cancels()) == 1


async def test_a_request_that_is_given_up_lets_its_cancel_go(host):
    async with reply_reporting_client() as client, _sent(client, host, 1) as (request,):
        cancel = _cancel(client, host, requestId=1)
        assert await _is_held(cancel, host)

        request.cancel()
        await asyncio.wait_for(cancel, _SOON)
    assert len(host.cancels()) == 1


@pytest.mark.parametrize(
    "params", [{"requestId": 2}, {"requestId": "1"}, {}], ids=["2", "'1'", "none"]
)
async def test_a_cancel_of_no_request_sent_here_is_not_held(params, host):
    async with reply_reporting_client() as client, _sent(client, host, 1):
        await asyncio.wait_for(_cancel(client, host, **params), _SOON)
    assert [message["params"] for message in host.cancels()] == [params]


async def test_an_answer_to_the_hosts_own_request_lets_no_cancel_go(host):
    """It carries the host's id, which can be the number of a request sent here."""
    async with reply_reporting_client() as client, _sent(client, host, 1):
        answer = {"id": 1, "result": {}}
        sending = asyncio.create_task(client.post(host.url, json=answer))
        async with asyncio.timeout(_SOON):
            while answer not in host.read:
                await asyncio.sleep(0.01)
        sending.cancel()
        await asyncio.wait({sending})
        cancel = _cancel(client, host, requestId=1)
        assert await _is_held(cancel, host)

        host.go[1].set()
        await asyncio.wait_for(cancel, _SOON)


async def test_the_end_of_the_client_ends_a_held_cancel(host):
    """It is not sent then: that would open a connection which nothing closes."""
    client = reply_reporting_client()
    async with _sent(client, host, 1):
        cancel = _cancel(client, host, requestId=1)
        assert await _is_held(cancel, host)

        await client.aclose()
        with pytest.raises(RuntimeError, match="closed"):
            await asyncio.wait_for(cancel, _SOON)
    assert host.cancels() == []
