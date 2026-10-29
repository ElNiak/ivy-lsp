"""What a reply carries on each hop, and the header every reply opens with.

On stdio the reader is the model or a plugin hook. Claude Code delivers a
reply's ``structuredContent`` in place of its text, so a stdio reply carries
the markdown alone, opening with its reply header. On the delegated HTTP hop
the reader is the delegating server, which re-renders from the dict, so the
dict rides along there. The header is never cut. The lines a delegator adds
to a host's reply (the route's banner, a warning) go inside the header;
``test_delegated_context.py`` and ``test_sidecar_busy_host.py`` pin those
through the delegation.
"""

from __future__ import annotations

import asyncio

import pytest

from ivy_lsp.infra.config import reset_config
from ivy_lsp.mcp import outcome as oc
from ivy_lsp.mcp import tools
from ivy_lsp.mcp.tools import preserved
from tests.helpers.reply import http_ctx, reply_header, reply_text

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _formatted(monkeypatch):
    """The production path: replies are formatted (the suite turns that off)."""
    monkeypatch.delenv("IVY_LSP_RAW_JSON", raising=False)
    monkeypatch.delenv("IVY_LSP_NO_CONTEXT_BANNER", raising=False)
    reset_config()
    yield
    reset_config()


def _handler(result: dict):
    @tools.safe_tool
    async def ivy_workspace():
        return dict(result)

    return ivy_workspace


def test_a_stdio_reply_carries_the_markdown_alone():
    reply = asyncio.run(_handler({"success": True, "workspace": "bgp"})())

    assert reply.structuredContent is None
    header = reply_header(reply)
    assert header["outcome"]["status"] == oc.PASS
    assert reply_text(reply).endswith("**workspace**: bgp")


def test_a_reply_on_the_delegated_hop_keeps_the_dict():
    reply = asyncio.run(
        _handler({"success": True, "workspace": "bgp"})(mcp_ctx=http_ctx())
    )

    assert reply.structuredContent["workspace"] == "bgp"
    assert reply.structuredContent["outcome"]["status"] == oc.PASS
    # The text is the same reply a stdio client reads.
    assert oc.parse_reply_header(reply_text(reply))["outcome"]["status"] == oc.PASS


def test_an_error_result_opens_with_its_reply_header_on_stdio():
    reply = tools._error_result(
        {"success": False, "tool": "ivy_verify", "message": "boom"},
        status=oc.INCOMPLETE,
        reason="timeout",
    )

    assert reply.isError is True
    text = reply_text(reply)
    assert text.split("\n")[0] == "**Outcome**: INCOMPLETE"
    header = reply_header(reply)
    assert header["outcome"]["reason"] == "timeout"
    assert header["message"] == "boom"
    assert "**Error** -- boom" in text


def test_the_result_cut_never_removes_a_header_line(monkeypatch):
    monkeypatch.setenv("IVY_LSP_MAX_RESULT_CHARS", "40")
    reset_config()
    result = {
        "success": True,
        "isolate": "iso_a",
        "message": "kept whole",
        "rows": [{"name": f"row{i}", "line": i} for i in range(200)],
    }

    text = tools._format_result("ivy_workspace", result)

    header = oc.parse_reply_header(text)
    assert header is not None
    assert header["isolate"] == "iso_a"
    assert header["message"] == "kept whole"
    assert "*Truncated at 40 chars." in text
    body = text.split("\n\n", 1)[1]
    assert len(body.split("\n\n---\n")[0]) == 40


def test_the_preserved_line_names_the_kept_files_path(tmp_path):
    (tmp_path / "protocol-testing" / "bgp").mkdir(parents=True)

    class _Ctx:
        root = str(tmp_path)

    result: dict = {"success": True}
    preserved.keep_tool_output(result, _Ctx(), "bgp", b"the whole output")

    assert isinstance(result[preserved.FIELD], dict)
    path = result[preserved.PATH_FIELD]
    assert path.endswith(result[preserved.FIELD]["digest"])
    with open(path, "rb") as kept:
        assert kept.read() == b"the whole output"
    header = oc.parse_reply_header(tools._format_result("ivy_verify", result))
    assert header["preserved_output"] == {**result[preserved.FIELD], "path": path}
