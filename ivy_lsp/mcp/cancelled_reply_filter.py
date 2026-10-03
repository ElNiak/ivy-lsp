"""Drop the standalone server's replies for request ids Claude Code cancelled.

When Claude Code cancels a call it sends ``notifications/cancelled``, and the SDK
still writes a reply for that id: its own ``{code: 0, "Request cancelled"}``
(``RequestResponder.cancel``), and sometimes a late real result. Claude Code drops
the connection on a reply for an id it already cancelled (map #9 ticket 21, N3: a
cold restart). ``startup._serve_stdio`` puts a :class:`CancelledReplyFilter`
between ``stdio_server()``'s two streams and the SDK's ``Server.run`` (ticket 26
ruling 8; ticket 21 ruling 2 and its CORRECTION).

The filter wraps each stream in a proxy rather than relaying through tasks, so it
adds no task group around ``Server.run``: an anyio task group wraps its body's
exception in another ``BaseExceptionGroup`` level, which would change what
``start_mcp``'s cancel-scope handler matches.

- **Read side.** Each item from stdin is returned to the SDK unchanged and in
  order, ``Exception`` items included. A ``tools/call`` and a
  ``notifications/cancelled`` are recorded before the SDK receives them, because
  the SDK writes its "Request cancelled" reply as soon as it processes the cancel.
- **Write side.** A ``JSONRPCResponse`` or ``JSONRPCError`` for a cancelled id is
  dropped with one DEBUG line. The id stays marked, because a late real result can
  follow the SDK's own reply. A reply for a tracked id that was not cancelled
  passes, and the entry is forgotten.
- **Eviction** (plan-time ruling P1(b) on Engine Landing 33). On every message in
  either direction, an entry whose age exceeds its bound is dropped. The bound is
  the request's delegation deadline: ``_runner_deadline(tool, arguments) +
  delegation_margin`` (61 R1). A cancel for an id with no tracked ``tools/call``
  is still remembered, with the ``default`` budget row's bound, aged from the
  cancel. A reply for an evicted id passes.
- **Closing.** Each proxy's ``aclose`` closes the stdio stream it wraps, and the
  read side ends when stdin's stream ends.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Callable, Union

import anyio.lowlevel
from anyio.abc import ObjectReceiveStream, ObjectSendStream
from mcp.shared.message import SessionMessage
from mcp.types import JSONRPCError, JSONRPCNotification, JSONRPCRequest, JSONRPCResponse

from ivy_lsp.infra.config import get_config
from ivy_lsp.mcp.tools import _runner_deadline

logger = logging.getLogger(__name__)

RequestId = Union[int, str]

# A tool name absent from the budget table, so ``_runner_deadline`` falls back to
# the ``default`` row for a cancel whose request was never tracked.
_UNTRACKED_TOOL = "<no tools/call seen>"


@dataclass
class _Entry:
    """One remembered request id."""

    tool: str | None
    started: float  # the request's arrival; the cancel's when untracked
    bound: float
    tracked: bool
    cancelled_at: float | None = None


def _request_id(value: Any) -> RequestId | None:
    """Return *value* when it can be a JSON-RPC request id, else None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, str)):
        return value
    return None


class CancelledReplyFilter:
    """Remember cancelled request ids and drop the SDK's replies for them.

    Args:
        clock: A monotonic clock in seconds; injectable for tests.
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        """Start with no tracked request and no cancelled id."""
        self._clock = clock
        self._entries: dict[RequestId, _Entry] = {}

    def wrap(
        self,
        read_stream: ObjectReceiveStream[SessionMessage | Exception],
        write_stream: ObjectSendStream[SessionMessage],
    ) -> tuple[
        ObjectReceiveStream[SessionMessage | Exception],
        ObjectSendStream[SessionMessage],
    ]:
        """Return the two streams to hand to ``Server.run`` in place of these.

        Args:
            read_stream: ``stdio_server()``'s receive stream (client to server).
            write_stream: ``stdio_server()``'s send stream (server to client).

        Returns:
            ``(read, write)`` proxies over the two streams.
        """
        return _ReadTap(self, read_stream), _ReplyFilter(self, write_stream)

    def is_cancelled(self, request_id: RequestId) -> bool:
        """Return True while *request_id* is remembered as cancelled.

        Args:
            request_id: The JSON-RPC id of a ``tools/call`` request.

        Returns:
            True when a cancel for the id was seen and the entry is not yet
            evicted or answered.
        """
        entry = self._entries.get(request_id)
        return entry is not None and entry.cancelled_at is not None

    def age_bound(self, request_id: RequestId) -> float | None:
        """Return the age in seconds past which *request_id* is evicted, if known.

        Args:
            request_id: The JSON-RPC id of a ``tools/call`` request or cancel.

        Returns:
            The request's delegation deadline plus ``delegation_margin`` (an
            untracked cancel gets the ``default`` row's), or None when the id
            is not remembered.
        """
        entry = self._entries.get(request_id)
        return entry.bound if entry is not None else None

    def _evict(self, now: float) -> None:
        expired = [
            rid
            for rid, entry in self._entries.items()
            if now - entry.started > entry.bound
        ]
        for rid in expired:
            del self._entries[rid]

    def _note_inbound(self, item: SessionMessage | Exception) -> None:
        now = self._clock()
        self._evict(now)
        if isinstance(item, Exception):
            return
        root = item.message.root
        if isinstance(root, JSONRPCRequest) and root.method == "tools/call":
            self._track(root, now)
        elif (
            isinstance(root, JSONRPCNotification)
            and root.method == "notifications/cancelled"
        ):
            self._mark_cancelled(root, now)

    def _track(self, request: JSONRPCRequest, now: float) -> None:
        rid = _request_id(request.id)
        if rid is None:
            return
        params = request.params or {}
        name = params.get("name")
        tool = name if isinstance(name, str) else None
        arguments = params.get("arguments")
        if not isinstance(arguments, dict):
            arguments = {}
        timeout = arguments.get("timeout")
        if isinstance(timeout, str):
            # FastMCP validates in lax mode, so ``safe_tool`` sees "900" as 900.0.
            try:
                arguments = {**arguments, "timeout": float(timeout)}
            except ValueError:
                pass
        bound = _runner_deadline(tool or _UNTRACKED_TOOL, arguments)
        self._entries[rid] = _Entry(
            tool=tool,
            started=now,
            bound=bound + get_config().delegation_margin,
            tracked=True,
        )

    def _mark_cancelled(self, note: JSONRPCNotification, now: float) -> None:
        rid = _request_id((note.params or {}).get("requestId"))
        if rid is None:
            return
        entry = self._entries.get(rid)
        if entry is None:
            bound = _runner_deadline(_UNTRACKED_TOOL, {})
            entry = _Entry(
                tool=None,
                started=now,
                bound=bound + get_config().delegation_margin,
                tracked=False,
            )
            self._entries[rid] = entry
        if entry.cancelled_at is None:
            entry.cancelled_at = now

    def _drops(self, message: SessionMessage) -> bool:
        """Return True when *message* is a reply for a cancelled id.

        A reply for a tracked id that was not cancelled forgets the entry.
        """
        now = self._clock()
        self._evict(now)
        root = message.message.root
        if not isinstance(root, (JSONRPCResponse, JSONRPCError)):
            return False
        rid = _request_id(root.id)
        if rid is None:
            return False
        entry = self._entries.get(rid)
        if entry is None:
            return False
        if entry.cancelled_at is None:
            del self._entries[rid]
            return False
        since_cancel = now - entry.cancelled_at
        if entry.tracked:
            logger.debug(
                "[MCP-CANCELLED] Dropped a reply for cancelled request %r (%s): "
                "%.1f s after the request, %.1f s after the cancel",
                rid,
                entry.tool or "tool unknown",
                now - entry.started,
                since_cancel,
            )
        else:
            logger.debug(
                "[MCP-CANCELLED] Dropped a reply for cancelled request %r "
                "(no tools/call seen): %.1f s after the cancel",
                rid,
                since_cancel,
            )
        return True


class _ReadTap(ObjectReceiveStream[Union[SessionMessage, Exception]]):
    """The SDK's read stream: stdin's items, recorded before they are returned."""

    def __init__(
        self,
        owner: CancelledReplyFilter,
        upstream: ObjectReceiveStream[SessionMessage | Exception],
    ) -> None:
        self._owner = owner
        self._upstream = upstream

    async def receive(self) -> SessionMessage | Exception:
        item = await self._upstream.receive()
        self._owner._note_inbound(item)
        return item

    async def aclose(self) -> None:
        await self._upstream.aclose()


class _ReplyFilter(ObjectSendStream[SessionMessage]):
    """The SDK's write stream: stdout, minus replies for cancelled ids."""

    def __init__(
        self,
        owner: CancelledReplyFilter,
        upstream: ObjectSendStream[SessionMessage],
    ) -> None:
        self._owner = owner
        self._upstream = upstream

    async def send(self, item: SessionMessage) -> None:
        if self._owner._drops(item):
            # A send stays a checkpoint even when nothing is written.
            await anyio.lowlevel.checkpoint()
            return
        await self._upstream.send(item)

    async def aclose(self) -> None:
        await self._upstream.aclose()
