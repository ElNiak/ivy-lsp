"""The delegator's call id and session id, carried to its host in ``_meta``.

ivy-lsp-performance 04, R5: a process that delegates a tool call puts its call
id and its session id in the request's ``_meta``; the host writes them as
``caller_call_id`` and ``caller_session`` on its ``call_start`` and
``call_end`` rows. The two records of one delegated call then join by id, even
when the reply is lost in flight.
"""

from __future__ import annotations

from typing import Any

from ivy_lsp.mcp.tools.full_output import request_context

#: The ``_meta`` key a delegator sends: ``{"call_id": …, "session_id": …}``.
META_KEY = "ivy-lsp/caller"


def meta_for_caller(call_id: str, session_id: str | None) -> dict[str, Any]:
    """Return the ``_meta`` entry naming the delegating call.

    Args:
        call_id: The delegator's id for the call, as its delegation rows carry it.
        session_id: The delegator's session id, or ``None`` when unresolved.

    Returns:
        A one-key mapping to merge into the request's ``_meta``.
    """
    return {META_KEY: {"call_id": call_id, "session_id": session_id}}


def caller_fields(mcp_ctx: Any) -> dict[str, Any]:
    """Return the delegator's ids for a host's call rows, or nothing.

    Args:
        mcp_ctx: The FastMCP context of the call, or ``None``.

    Returns:
        ``{"caller_call_id": …, "caller_session": …}`` when the call's
        ``_meta`` names its caller, else an empty mapping (a local call).
    """
    meta = getattr(request_context(mcp_ctx), "meta", None)
    extra = getattr(meta, "model_extra", None) or {}
    caller = extra.get(META_KEY)
    if not isinstance(caller, dict):
        return {}
    return {
        "caller_call_id": caller.get("call_id"),
        "caller_session": caller.get("session_id"),
    }
