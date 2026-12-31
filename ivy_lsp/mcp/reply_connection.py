"""The HTTP client of a connection to a Language Server, which reports a lost reply.

A reply over streamable HTTP is a stream of its own, open from the request until the
reply. When the server's process ends, the system closes that stream at once. The mcp
SDK's client tells the waiting call nothing of the end, so the call would wait out its
whole deadline for a reply that can no longer come.

The client made here ends such a stream with the error reply the protocol has for a
closed connection, under the request's own id, so the SDK raises it in the call that
waits. Nothing else could bring the reply: the server keeps no record to resume a stream
from. A server that is slow, or stands still, keeps its stream open and is waited for.

It also holds a cancel until the server has begun its reply to the request that the
cancel names. The SDK sends the two side by side, and a server drops a cancel that comes
before its request. A request that ends without a reply lets its cancel go. The SDK
sends no later message while a cancel is held; who sends the cancel bounds that wait.

And it leaves a session open while a reply that has begun is awaited. The SDK's client
ends the session when its caller stops waiting, and from mcp 1.27 on a server stops the
calls of a session that ends. The run is to go on, so that a repeat of the call finds
its result. Before the reply's headers arrive, the end of the session still goes out.

The server is always on this machine, at an ``http://127.0.0.1`` address, and each call
makes a client of its own. So the client is made without what only a remote server
needs: it loads no web certificate and reads no proxy variable.

This module imports the ``mcp`` extra; :mod:`ivy_lsp.mcp.client` loads it on a call.
"""

from __future__ import annotations

import json
import ssl
from collections.abc import AsyncIterator
from typing import Any

import anyio
import httpx
from mcp import types


def reply_reporting_client(
    headers: dict[str, str] | None = None,
    timeout: httpx.Timeout | None = None,
    auth: httpx.Auth | None = None,
) -> httpx.AsyncClient:
    """Return an HTTP client for this machine that reports a reply that was lost.

    It is an ``httpx_client_factory`` of the SDK's ``streamablehttp_client``. Each
    request is watched on its own. The client follows no redirect. An ``https`` address
    is always refused, because the client trusts no certificate.

    Args:
        headers: Headers to send with every request.
        timeout: The timeouts; when omitted, the SDK's own defaults: 30 seconds, and
            300 for a read.
        auth: The authentication to use.

    Returns:
        The client.
    """
    return _CancelHoldingClient(
        headers=headers,
        timeout=timeout if timeout is not None else httpx.Timeout(30.0, read=300.0),
        auth=auth,
        # A proxy is for reaching other machines.
        trust_env=False,
        # A context with no certificate loaded; httpx's own would load the web's.
        verify=ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT),
    )


class _CancelHoldingClient(httpx.AsyncClient):
    """A client that ends no request of the server's before its time.

    It sends a cancel only after the request it names is answered, and the end of the
    session only when no begun reply is awaited. Before the headers of a reply arrive,
    the end still goes out.

    The SDK streams each request, so it is answered once its reply begins. A request
    that fails, or is given up, lets its cancel go too. A cancel of a request that
    this client did not send is not held.
    """

    def __init__(self, **options: Any) -> None:
        super().__init__(event_hooks={"response": [self._watch_the_reply]}, **options)
        # By the id of each request sent: set when a cancel of it may leave.
        self._may_be_cancelled: dict[str | int, anyio.Event] = {}
        # The streams that are to carry a reply and did not yet, or never will.
        self._awaited: set[_ReplyStream] = set()

    async def send(self, request: httpx.Request, **options: Any) -> httpx.Response:
        """Send *request*, a cancel or the session's end only when it may leave."""
        if request.method == "DELETE" and self._awaited:
            # What a server answers that lets no client end a session.
            return httpx.Response(405, request=request)
        message = json.loads(request.content) if request.method == "POST" else {}
        if message.get("method") == "notifications/cancelled":
            named = message.get("params", {}).get("requestId")
            if named in self._may_be_cancelled:
                await self._may_be_cancelled[named].wait()
        # An answer to the server's own request carries the server's id.
        if "method" not in message or "id" not in message:
            return await super().send(request, **options)
        may_be_cancelled = self._may_be_cancelled[message["id"]] = anyio.Event()
        try:
            return await super().send(request, **options)
        finally:
            may_be_cancelled.set()

    async def _watch_the_reply(self, response: httpx.Response) -> None:
        """Put a :class:`_ReplyStream` around the stream that is to carry a reply."""
        kind = response.headers.get("content-type", "").lower()
        if response.request.method != "POST" or not kind.startswith(
            "text/event-stream"
        ):
            return
        message = json.loads(response.request.content)
        if "id" in message:
            response.stream = _ReplyStream(
                response.stream, message["id"], self._awaited
            )


class _ReplyStream(httpx.AsyncByteStream):
    """A reply's stream which, when it ends without the reply, ends in an error reply.

    The SDK closes the stream as soon as it has read the reply, so what follows the
    last byte is read only when no reply came. A stream that is closed before that has
    brought its reply, and leaves *awaited*.
    """

    def __init__(
        self,
        stream: httpx.AsyncByteStream,
        request_id: str | int,
        awaited: set[_ReplyStream],
    ) -> None:
        self._stream = stream
        self._rpc_id = request_id
        self._awaited = awaited
        self._lost = False
        awaited.add(self)

    async def __aiter__(self) -> AsyncIterator[bytes]:
        why = ""
        try:
            async for chunk in self._stream:
                yield chunk
        except httpx.TimeoutException:
            # The server is silent, not gone: the caller's deadline judges that.
            self._lost = True
            raise
        except httpx.TransportError as exc:
            why = f" ({type(exc).__name__}: {exc})"
        self._lost = True
        error = types.JSONRPCError(
            jsonrpc="2.0",
            id=self._rpc_id,
            error=types.ErrorData(
                code=types.CONNECTION_CLOSED,
                message=f"the server closed the connection before its reply{why}",
            ),
        )
        # The empty line ends an event that was cut in the middle.
        yield f"\n\nevent: message\ndata: {error.model_dump_json()}\n\n".encode()

    async def aclose(self) -> None:
        if not self._lost:
            self._awaited.discard(self)
        await self._stream.aclose()
