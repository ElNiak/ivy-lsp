"""Read an ivy-tools reply the way its readers do.

A reply on stdio is markdown that opens with its reply header and carries no
``structuredContent``: Claude Code delivers that field in place of the text,
so only the delegated HTTP hop, whose delegator re-renders from the dict,
keeps it. Tests about what the model or a hook receives read the header;
tests about the delegated hop answer as that hop does.
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

from ivy_lsp.mcp import outcome as oc
from ivy_lsp.mcp.tools import full_output
from tests.helpers.mcp_helpers import extract_text


def reply_text(result: Any) -> str:
    """The text of a reply's first content block."""
    return result.content[0].text


def reply_header(result: Any) -> dict:
    """The reply header of a stdio reply, as the plugin's hooks read it.

    Args:
        result: A ``CallToolResult`` answered on stdio.

    Returns:
        :func:`ivy_lsp.mcp.outcome.parse_reply_header` of its text.

    Raises:
        AssertionError: The reply carries ``structuredContent``, or its text
            opens with no reply header.
    """
    assert result.structuredContent is None, (
        "a stdio reply carries no structuredContent, got "
        f"{result.structuredContent!r}"
    )
    parsed = oc.parse_reply_header(reply_text(result))
    assert parsed is not None, f"no reply header: {reply_text(result)[:300]!r}"
    return parsed


def http_ctx(meta: Any = None) -> SimpleNamespace:
    """An ``mcp_ctx`` for a call that arrived over HTTP from a delegator."""
    return SimpleNamespace(request_context=SimpleNamespace(meta=meta, request=object()))


@contextlib.contextmanager
def on_http() -> Iterator[None]:
    """Answer as the delegated HTTP hop does, for a reply built outside safe_tool."""
    token = full_output.reply_on_http.set(True)
    try:
        yield
    finally:
        full_output.reply_on_http.reset(token)


def app_payload(result) -> dict:
    """The payload of a tool called through a real FastMCP app.

    The dict when the reply carries one (the delegated hop's), else what a
    reader on stdio gets: the reply header's values, under their wire names.

    Args:
        result: What ``call_tool`` returned.

    Returns:
        The payload.
    """
    structured = getattr(result, "structuredContent", None)
    if isinstance(structured, dict):
        return structured
    if isinstance(result, tuple) and isinstance(result[1], dict):
        # FastMCP's (content, structured) pair.
        structured = result[1]
        return (
            json.loads(structured["result"]) if "result" in structured else structured
        )
    content = getattr(result, "content", None)
    text = content[0].text if content else extract_text(result)
    header = oc.parse_reply_header(text)
    return header if header is not None else json.loads(text)
