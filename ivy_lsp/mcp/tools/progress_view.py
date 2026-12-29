"""``ivy_status(mode="progress")``: the table of calls and jobs, where they run.

The poll lists every record this process's registry
(:mod:`ivy_lsp.infra.progress`) holds, in flight or finished inside
``progress_retention``, answered from where the work runs. A process that
holds a sidecar host asks it for its own table and merges the two: the one
``ivy_status`` answer that reads another process. ``ivy_status`` stays
``local_only``, so the host's table is fetched with
:func:`~ivy_lsp.mcp.client.call_sidecar_once` directly, inside the poll's
budget. The host holds no sidecar, so
it answers its own table and never merges further.

The merge: every record of this process is
listed, tagged ``where: "this server"``; a host record whose
``extra.caller_call_id`` is the id of one of them -- the host's record of a
call this process sent it -- takes that record's place, tagged ``where:
"host <port>"``; and the host's other records are listed too. Each process
lists its own jobs, and no job is paired across them: the stdio server its
model and graph builds (``semantic_model``, ``requirement_graph``), a Language
Server its own compiles (``compile:<file>``). The poll leaves itself out: its
own record, and the host's record of its fetch.
Every finished ``ivy_status`` call is left out too, this server's and the
host's alike, so earlier polls never crowd out the work the table is for; an
unfinished one stays listed.

A host not answering in time, not reached, or answering with no table leaves
this server's records, the error under ``host`` and a warning: never a silent
omission. The bound is a reporting deadline: it ends this poll's wait for the
host's answer.
"""

from __future__ import annotations

import time
from typing import Any

import anyio

from ivy_lsp.infra.config import get_config
from ivy_lsp.infra.observability import get_session_logger
from ivy_lsp.infra.observability.core import get_call_id
from ivy_lsp.infra.progress import FINISHED_PHASES, progress
from ivy_lsp.mcp import client as sidecar_client
from ivy_lsp.mcp.tools import NOT_REACHED_REASON
from ivy_lsp.mcp.tools.caller_meta import meta_for_caller

#: The tool and the mode this module answers, which it also asks of the host.
TOOL = "ivy_status"
MODE = "progress"

#: Where a record of this process runs.
THIS_SERVER = "this server"

#: Seconds of the poll's budget kept for the merge and the reply once the
#: host's table is in: the host fetch is bounded by the rest.
REPLY_RESERVE_S = 1.0


async def progress_answer(call_id: str | None = None) -> dict:
    """Answer ``ivy_status(mode="progress")`` from this process's table and its host's.

    Records in flight come first, then finished ones, each group by start.
    No finished ``ivy_status`` call is listed, from either table.

    Args:
        call_id: The one record to answer with: the record whose ``id`` is
            *call_id*, or whose ``extra.caller_call_id`` is (the host's record
            of a call this process sent, or of another session's). None lists
            every record. A finished ``ivy_status`` call is never found.

    Returns:
        ``{success, records, host, retention_s}``. Each record is a poll view
        (:meth:`~ivy_lsp.infra.progress.ProgressRegistry.records`) with
        ``where``. ``host`` is None when this process holds no sidecar host,
        else ``{port, route, error}``, ``error`` None once the host's table
        was read. ``warnings`` and ``message`` say when the host was not
        read, so the reply header names it on a PASS;
        ``message`` also says when *call_id* names no record held, after the
        host's sentence when both apply.
    """
    started = time.monotonic()
    retention = get_config().progress_retention
    polling_id = get_call_id()
    own = [
        {**view, "where": THIS_SERVER}
        for view in progress.records()
        if view["id"] != polling_id
    ]
    records = own
    host: dict[str, Any] | None = None
    warnings: list[str] = []
    messages: list[str] = []
    port = sidecar_client.get_sidecar_port()
    if port is not None:
        table, error = await _host_table(port, polling_id, started)
        host = {
            "port": port,
            "route": sidecar_client.sidecar_route_rule(port),
            "error": error,
        }
        if table is None:
            not_read = (
                f"The host on port {port} was not read ({error}); only this "
                "server's records are listed."
            )
            warnings.append(not_read)
            messages.append(not_read)
        else:
            records = _merged(own, table, port, polling_id)
    # After the merge, so the host's records of earlier fetches go as well.
    records = [record for record in records if not _finished_status_call(record)]
    records = sorted(records, key=_in_flight_first)
    if call_id is not None:
        records = [
            record
            for record in records
            if call_id in (record.get("id"), _caller_call_id(record))
        ]
    result: dict[str, Any] = {
        "success": True,
        "records": records,
        "host": host,
        "retention_s": retention,
    }
    if call_id is not None and not records:
        messages.append(
            f"No record of id {call_id!r} is held: a finished record is kept "
            f"{retention:g} s (progress_retention); a finished ivy_status call "
            "is never listed."
        )
    if messages:
        result["message"] = " ".join(messages)
    if warnings:
        result["warnings"] = warnings
    return result


async def _host_table(
    port: int, polling_id: str | None, started: float
) -> tuple[list[dict] | None, str | None]:
    """Ask the host on *port* for its table, inside what is left of the budget.

    The whole fetch -- the handshake, the wait and the teardown -- is bounded
    by the poll's budget less :data:`REPLY_RESERVE_S`, counted from *started*:
    ``call_sidecar_once`` bounds its handshake and its teardown on their own,
    each by ``sidecar_handshake_timeout``, which alone may outlast the budget.

    Args:
        port: The held host's port.
        polling_id: The poll's own call id, sent to the host as its caller.
        started: ``time.monotonic()`` when the poll's body started.

    Returns:
        ``(records, None)`` with the host's records, or ``(None, why)``.
    """
    budget = get_config().effective_tool_timeout(TOOL)
    bound = budget - (time.monotonic() - started) - REPLY_RESERVE_S
    if bound <= 0:
        return None, f"the {budget:g} s budget left no time to ask the host"
    meta = None
    if polling_id is not None:
        meta = meta_for_caller(polling_id, get_session_logger().session_id)
    reply: Any = None
    with anyio.move_on_after(bound) as scope:
        reply = await sidecar_client.call_sidecar_once(
            port, TOOL, {"mode": MODE}, bound, meta=meta
        )
    if scope.cancelled_caught:
        return (
            None,
            f"no answer within the {bound:.1f} s left of the {budget:g} s budget",
        )
    if reply is None:
        return None, NOT_REACHED_REASON
    if isinstance(reply, sidecar_client.LostInFlight):
        return None, f"no answer: {reply.cause}"
    data = getattr(reply, "structuredContent", None)
    rows = data.get("records") if isinstance(data, dict) else None
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        said = data.get("message") if isinstance(data, dict) else None
        return None, "the host answered with no progress table" + (
            f": {said}" if said else ""
        )
    return rows, None


def _merged(
    own: list[dict], table: list[dict], port: int, polling_id: str | None
) -> list[dict]:
    """This server's records, each paired one replaced by the host's, then the rest.

    Args:
        own: This server's records, tagged, the poll's own left out.
        table: The host's records, as it answered them.
        port: The host's port, for their ``where``.
        polling_id: The poll's own call id: the host's record of the fetch is
            left out.

    Returns:
        The merged records.
    """
    where = f"host {port}"
    own_ids = {record["id"] for record in own}
    paired: dict[str, list[dict]] = {}
    others: list[dict] = []
    for row in table:
        caller = _caller_call_id(row)
        if polling_id is not None and caller == polling_id:
            continue
        tagged = {**row, "where": where}
        if isinstance(caller, str) and caller in own_ids:
            paired.setdefault(caller, []).append(tagged)
        else:
            others.append(tagged)
    merged: list[dict] = []
    for record in own:
        merged.extend(paired.get(record["id"], [record]))
    return merged + others


def _finished_status_call(record: dict) -> bool:
    """Whether *record* is a finished ``ivy_status`` call, which no answer lists."""
    return record.get("name") == TOOL and record.get("phase") in FINISHED_PHASES


def _caller_call_id(record: dict) -> Any:
    """The delegating call's id a record names in ``extra``, or None."""
    extra = record.get("extra")
    return extra.get("caller_call_id") if isinstance(extra, dict) else None


def _in_flight_first(record: dict) -> tuple[bool, str]:
    """The sort key: unfinished before finished, then by the wall-clock start."""
    return record.get("phase") in FINISHED_PHASES, str(record.get("started_at") or "")
