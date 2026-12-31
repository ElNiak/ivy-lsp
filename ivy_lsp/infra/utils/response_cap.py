"""A result's uncut lists, and the size backstop that cuts a response's main list.

A handler that cuts a list remembers the list uncut first (:func:`remember_uncut`),
under :data:`UNCUT_KEY`, so the reply's whole result can put it back. The MCP layer
(:mod:`ivy_lsp.mcp.tools.whole_result`) keeps that whole and names it in the reply.

The backstop (:func:`cap_response`) lives here, below both the Language Server
views and the pattern analysis, because each of them cut a response that grew
past :data:`MAX_RESPONSE_BYTES` and each kept a copy of it. A cut says the list's
whole length as ``<list>_total``, as a ``max_items`` cut does, and remembers the
list uncut.
"""

from __future__ import annotations

import json
from typing import Any

#: The result key a handler's cut lists are remembered under, uncut. Never
#: rendered (it starts with ``_``); removed before the result reaches its
#: reader, or handed back to a delegator that asked for it.
UNCUT_KEY = "_uncut"

#: The largest response, serialized, whose main list :func:`cap_response` leaves whole.
MAX_RESPONSE_BYTES = 2 * 1024 * 1024


def remember_uncut(result: dict[str, Any], key: str, items: Any) -> None:
    """Remember *items*, the uncut value of *result*'s *key*, before a handler cuts it.

    The first value remembered for a key is kept: a list cut twice is remembered
    as it was before the first cut.

    Args:
        result: The tool's result, changed in place.
        key: The result key the cut value goes under.
        items: The value before the cut.
    """
    uncut = result.setdefault(UNCUT_KEY, {})
    uncut.setdefault(key, items)


def _size(response: dict[str, Any]) -> int:
    """The response's serialized length, its remembered lists left out."""
    return len(json.dumps({k: v for k, v in response.items() if k != UNCUT_KEY}))


def cap_response(
    response: dict[str, Any], list_key: str, total_key: str | None = None
) -> dict[str, Any]:
    """Cut *response*'s *list_key* to its longest prefix within the size backstop.

    The backstop is :data:`MAX_RESPONSE_BYTES`.

    A response that fits is returned as it stands. One that does not keeps the
    longest prefix of its list that fits, says the list's whole length under
    *total_key*, and remembers the list uncut (:func:`remember_uncut`).

    Args:
        response: The response, changed in place.
        list_key: The key of its main list.
        total_key: The key the list's whole length goes under: the one its
            other cuts already use, so one list has one total. Defaults to
            ``<list_key>_total``.

    Returns:
        *response*.
    """
    if _size(response) <= MAX_RESPONSE_BYTES:
        return response
    items = response.get(list_key, [])
    lo, hi = 0, len(items)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        response[list_key] = items[:mid]
        if _size(response) <= MAX_RESPONSE_BYTES:
            lo = mid
        else:
            hi = mid - 1
    response[list_key] = items[:lo]
    if lo < len(items):
        remember_uncut(response, list_key, items)
        response[total_key or f"{list_key}_total"] = len(items)
    return response
