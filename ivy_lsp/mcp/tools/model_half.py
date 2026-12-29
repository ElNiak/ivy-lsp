"""The model half of ``ivy_rfc``'s section reply, from the server that serves coverage.

A section call with ``analyze`` and an active workspace is answered in the MCP
process, whose RFC half is whole. Its model half -- the section's requirements
as the workspace's model holds them, their tagged lines and test entry points,
the unlisted lines and the analysed state -- is asked of the host a delegated
``ivy_coverage`` call would be sent to, by one ``ivy_rfc`` sub-call that carries
:data:`META_KEY` in its ``_meta``:

- **The delegator** (:func:`ask`) picks the host as every delegated call does
  (the session's own Language Server, else the workspace slot's host, and only
  one stating the same layers), records the sub-call as a delegation, and sends
  the session's whole selection and the deadline the host must answer within.
  Its own wait ends a margin later, inside the outer call's budget.
- **The host** (:func:`note_request`, :func:`asked`) reads the model half for
  the selection it was sent, with every list whole; it neither joins, cuts nor
  keeps. Past its deadline it answers late (:func:`late`) instead.

What the delegator gets is an :class:`Answer`: the model half; late or lost
(the block withheld and never read again in this call, since the host may still
be reading it; one that has ended is not, and the warning says that the same
call again reads the block here); or a reason the block is read in the MCP
process after all -- the call was not sent, the host's engine predates the
model half, or the host answered an error.
"""

from __future__ import annotations

import asyncio
import contextvars
import math
from dataclasses import dataclass, field
from typing import Any

from ivy_lsp.core.workspace.active_workspace import ActiveWorkspace
from ivy_lsp.infra.observability import get_logger
from ivy_lsp.mcp import client as sidecar_client
from ivy_lsp.mcp import outcome as _outcome
from ivy_lsp.mcp.tools.caller_meta import meta_for_caller
from ivy_lsp.mcp.tools.full_output import arrived_from_another_process, request_context

logger = get_logger(__name__)

#: The tool the sub-call runs on the host.
TOOL = "ivy_rfc"

#: The ``_meta`` key a delegator sends: ``{"selection": <ActiveWorkspace.state()>,
#: "deadline_s": <seconds>}``.
META_KEY = "ivy-lsp/model-half"

#: The host's answer: the model half, or ``None`` when it read none (its
#: reading withheld or left out), with :data:`WARNINGS_KEY` saying why.
HALF_KEY = "model_half"

#: The warnings of the host's own reading, apart from any its ``safe_tool`` adds.
WARNINGS_KEY = "model_half_warnings"

#: The host's late answer: ``{"seconds": <the deadline it was sent>}``.
LATE_KEY = "model_half_late"

#: Why the block is read in the MCP process although the host answered: its
#: answer carries no model half and no error, as an engine that does not read
#: :data:`META_KEY` answers the sub-call. The host has finished, so nothing
#: runs twice.
OLD_HOST_REASON = "the host's engine predates the model half"

#: Why the block is read in the MCP process after the host answered an error.
HOST_ERROR_REASON = "the host answered an error: {message}"

_asked: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "ivy_model_half_asked", default=None
)


# ---------------------------------------------------------------------------
# The host side
# ---------------------------------------------------------------------------


def note_request(mcp_ctx: Any) -> None:
    """Record the model-half request of the call being answered, or none.

    ``safe_tool`` calls this at the start of every call. Only a call that
    arrived over HTTP, from a delegating process, can ask for the model half.

    Args:
        mcp_ctx: The FastMCP context of the call, or ``None``.
    """
    marker = None
    if arrived_from_another_process(mcp_ctx):
        meta = getattr(request_context(mcp_ctx), "meta", None)
        extra = getattr(meta, "model_extra", None) or {}
        found = extra.get(META_KEY)
        if isinstance(found, dict):
            marker = found
    _asked.set(marker)


def asked() -> dict[str, Any] | None:
    """The model-half request of the call being answered, or ``None``."""
    return _asked.get()


def selection_of(marker: dict[str, Any]) -> ActiveWorkspace | None:
    """The selection a request was sent for, or ``None`` when it cannot be read."""
    selection = marker.get("selection")
    if not isinstance(selection, dict):
        return None
    try:
        return ActiveWorkspace.from_state(selection)
    except (TypeError, ValueError):
        return None


def deadline_of(marker: dict[str, Any]) -> float | None:
    """The seconds a request gives the host, or ``None`` when it names none."""
    value = marker.get("deadline_s")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    seconds = float(value)
    return seconds if math.isfinite(seconds) and seconds > 0 else None


def late(seconds: float) -> dict[str, Any]:
    """The host's answer when its reading outlasts *seconds*, the deadline sent."""
    return {"status": "ok", LATE_KEY: {"seconds": seconds}}


# ---------------------------------------------------------------------------
# The delegator side
# ---------------------------------------------------------------------------


def server_name(route: str | None) -> str:
    """How a withheld block's warning names the host a route reached."""
    if route == sidecar_client.ROUTE_OWN:
        return "this session's Language Server"
    if route == sidecar_client.ROUTE_SLOT:
        return "the workspace slot's host"
    return "the Language Server"


def _seconds(value: float) -> str:
    return f"{round(value, 1):g}"


@dataclass(frozen=True)
class Answer:
    """What asking the held host for the model half came to.

    Attributes:
        half: The host's model half, every list whole; ``None`` otherwise.
        returned: Whether the host answered with a model half, read or not
            (``half`` is ``None`` when its reading was withheld or left out).
        route: The rule the host was held by (``own`` or ``slot``) when the
            sub-call was sent.
        late_s: When the host did not answer in time: the seconds it had.
        lost: Whether the answer was lost on the way.
        host_ended: Whether it was lost because the host has ended.
        reason: Why the block is read in the MCP process: the call was not
            sent, or the host answered with no model half.
        warnings: The host's reading's warnings, then a ``slot_host_answered``
            warning when another session's Language Server answered.
    """

    half: dict[str, Any] | None = None
    returned: bool = False
    route: str | None = None
    late_s: float | None = None
    lost: bool = False
    host_ended: bool = False
    reason: str | None = None
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def withheld_warning(self) -> str | None:
        """The warning of a block withheld late or lost; ``None`` otherwise."""
        server = server_name(self.route)
        if self.late_s is not None:
            return (
                f"The model information is withheld: {server} did not answer "
                f"within {_seconds(self.late_s)} s; it is not read again here."
            )
        if self.host_ended:
            return (
                f"The model information is withheld: {server} ended before it "
                "answered. The same call again reads it in the MCP process."
            )
        if self.lost:
            return (
                f"The model information is withheld: {server}'s answer was lost "
                "before it arrived; it is not read again here."
            )
        return None


async def ask(
    ctx: Any,
    ws: ActiveWorkspace,
    rfc: str,
    section: str,
    *,
    wait: float,
    host_deadline: float,
) -> Answer:
    """Ask the held host for the section's model half, for *ws*.

    Args:
        ctx: This process's tool context: its selection is compared with the
            host's, as for every delegated call.
        ws: The session's selection, sent whole: group, layers, tests and
            granularity.
        rfc: The section's RFC as the document names it.
        section: The section's number.
        wait: How long to wait for the answer once the sub-call is sent.
        host_deadline: The seconds the host has to answer, below *wait*.

    Returns:
        The :class:`Answer`.
    """
    # Lazy: this package's __init__ imports this module.
    from ivy_lsp.infra.config import get_config
    from ivy_lsp.mcp.tools import (
        NOT_REACHED_REASON,
        _DelegationRecord,
        _new_call_id,
        _returned_outcome,
        held_host,
    )

    cfg = get_config()
    kwargs = {"mode": "section", "number": rfc, "section": section, "analyze": True}
    # A sub-call of the call running here, with an id of its own: its
    # delegation rows and the host's caller ids name the sub-call, not the
    # call that asked for the model half.
    call_id = _new_call_id(TOOL)
    held = held_host(TOOL, kwargs, ctx, cfg, call_id=call_id)
    if isinstance(held, str):
        return Answer(reason=held)
    port, rule = held
    record = _DelegationRecord.open(cfg, TOOL, kwargs, port, rule, call_id=call_id)
    logger.debug(
        "[TOOL-ROUTE] %s model half -> sidecar (port %s, %s, wait %g s, host "
        "deadline %g s)",
        TOOL,
        port,
        rule or "rule not recorded",
        wait,
        host_deadline,
    )
    slot_warning = sidecar_client.slot_answer_warning(
        port, rule, record.host_session_id
    )
    extra = (slot_warning,) if slot_warning else ()
    meta = {
        **meta_for_caller(record.call_id, record.session.session_id),
        META_KEY: {"selection": ws.state(), "deadline_s": host_deadline},
    }
    try:
        result = await sidecar_client.call_sidecar_once(
            port, TOOL, kwargs, wait, meta=meta
        )
    except asyncio.CancelledError:
        record.close("cancelled")
        raise
    if result is None:
        record.close("not_sent", reason=NOT_REACHED_REASON)
        return Answer(reason=NOT_REACHED_REASON)
    if isinstance(result, sidecar_client.LostInFlight):
        record.close("lost")
        if result.timed_out:
            return Answer(route=rule, late_s=wait, warnings=extra)
        return Answer(
            route=rule, lost=True, host_ended=result.host_ended, warnings=extra
        )

    fields = _returned_outcome(result)
    record.close("returned", **fields)
    data = getattr(result, "structuredContent", None)
    data = data if isinstance(data, dict) else {}
    if HALF_KEY in data:
        half = data[HALF_KEY]
        own = [str(w) for w in data.get(WARNINGS_KEY) or []]
        return Answer(
            half=half if isinstance(half, dict) else None,
            returned=True,
            route=rule,
            warnings=(*own, *extra),
        )
    if isinstance(data.get(LATE_KEY), dict):
        return Answer(route=rule, late_s=host_deadline, warnings=extra)
    if fields.get("outcome") == _outcome.INCOMPLETE:
        # The host's own safe_tool gave up on the call (its queue, its budget).
        return Answer(route=rule, late_s=host_deadline, warnings=extra)
    if getattr(result, "isError", False) or fields.get("outcome") == _outcome.ERROR:
        message = data.get("message") or data.get("error") or "no message"
        return Answer(reason=HOST_ERROR_REASON.format(message=message))
    return Answer(reason=OLD_HOST_REASON)
