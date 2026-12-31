"""Every ivy-tools result opens with its outcome, whichever tool gives it.

The first line a reader gets of a reply is ``**Outcome**:`` and its status, so no
hook has to put a verdict in front of a result. The tools are taken from the
server's own list and called on an empty workspace, once for each value of each
argument that has a fixed set of them, such as ``mode`` or ``action``. A new tool
or a new mode is therefore called without a change here. The acts on a home's
record count beside ``action="record"`` only, so they have a test of their own.

Two answers of this server carry no outcome, and the last tests hold what they are
instead:

- a call whose arguments the server refuses, or that names no tool: the MCP
  library answers it before any ivy-tools code runs;
- a result that is neither text nor a dict: it goes out as the tool returned it.
  No tool returns one here.

Limits. A placeholder stands for each required argument, so most tools that need
a file answer that it was not found, and each act on the record is refused. One
argument varies at a time, so apart from those acts a value that counts only
beside another one does not reach its own code. A call that another server runs
is not made here, and its reply may carry none: ``tests/test_delegated_context.py``
holds that one.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError

from ivy_lsp.mcp import outcome as oc
from ivy_lsp.mcp.tools import get_tool_metrics, safe_tool
from tests.helpers.mcp_helpers import get_mcp_app

pytestmark = pytest.mark.unit

#: What stands for a required argument that has no fixed set of values, by type.
_PLACEHOLDERS = {"string": "x", "integer": 1, "number": 1.0, "boolean": False}


@pytest.fixture(autouse=True)
def _as_a_session_gets_them(monkeypatch: pytest.MonkeyPatch) -> None:
    """Format the replies, which the suite turns off, and fetch nothing."""
    monkeypatch.delenv("IVY_LSP_RAW_JSON", raising=False)
    monkeypatch.setenv("IVY_LSP_RFC_OFFLINE", "1")


def _choices(spec: dict) -> list:
    """The fixed values an argument's schema allows, or none."""
    return [v for one in (spec, *spec.get("anyOf", ())) for v in one.get("enum", ())]


def _calls(tool: str, schema: dict) -> list[dict]:
    """The arguments to call a tool with: one call per fixed value it takes."""
    specs = schema["properties"]
    required = {}
    for name in schema.get("required", ()):
        spec = specs[name]
        values = _choices(spec) or [_PLACEHOLDERS.get(spec.get("type"))]
        assert values[0] is not None, f"{tool}: no placeholder for {name}: {spec}"
        required[name] = values[0]
    calls = [
        {**required, name: value}
        for name, spec in specs.items()
        for value in _choices(spec)
    ]
    return calls or [required]


def _text(reply: Any) -> str:
    """The text a reply opens with, empty when it holds no block."""
    blocks = getattr(reply, "content", reply)
    return blocks[0].text if blocks else ""


async def _opens_without_outcome(app: FastMCP) -> list[str]:
    """Call every tool the server lists; describe each reply that states no outcome.

    A reply to a tool that crashed is described too: its outcome is the
    wrapper's, and says nothing of what the tool answers.
    """
    tools = await app.list_tools()
    assert tools, "the server lists no tool"
    found = []
    for tool in tools:
        for arguments in _calls(tool.name, tool.inputSchema):
            text = _text(await app.call_tool(tool.name, arguments))
            header = oc.parse_reply_header(text)
            status = header and header["outcome"]["status"]
            if status not in oc.STATUSES or "Internal error in" in text:
                found.append(f"{tool.name}({arguments}): {text[:120]!r}")
    return found


async def test_every_tool_the_server_lists_opens_with_its_outcome(
    tmp_path: Path,
) -> None:
    found = await _opens_without_outcome(get_mcp_app(str(tmp_path)))

    assert not found, "these replies do not open with an outcome:\n  " + (
        "\n  ".join(found)
    )


async def test_every_act_on_the_record_opens_with_its_outcome(tmp_path: Path) -> None:
    """Each act is given no field, so it is refused, and the reply names it."""
    (tmp_path / "protocol-testing" / "x").mkdir(parents=True)
    app = get_mcp_app(str(tmp_path))
    schemas = {tool.name: tool.inputSchema for tool in await app.list_tools()}
    acts = _choices(schemas["ivy_workflow_state"]["properties"]["act"])
    assert acts, "the schema names no act"

    for act in acts:
        call = {"action": "record", "protocol": "x", "act": act}
        text = _text(await app.call_tool("ivy_workflow_state", call))
        header = oc.parse_reply_header(text)
        assert header, f"{act}: {text[:120]!r}"
        assert header["outcome"]["status"] == oc.ERROR, act
        assert header["outcome"]["detail"].startswith(f"{act} refused: "), act


async def test_a_tool_that_leaves_its_outcome_out_is_named(tmp_path: Path) -> None:
    """The control: a tool registered without ``safe_tool``, and one that crashes."""

    async def ivy_bare(mode: str = "a") -> dict:
        return {"success": True, "mode": mode}

    @safe_tool
    async def ivy_crashing() -> dict:
        raise KeyError("x")

    app = get_mcp_app(str(tmp_path))
    app.tool(structured_output=False)(ivy_bare)
    app.tool(structured_output=False)(ivy_crashing)

    found = await _opens_without_outcome(app)

    assert [line.split("(")[0] for line in found] == ["ivy_bare", "ivy_crashing"]


async def _reply_of(answer: Callable[[], Any]) -> Any:
    """What the server replies for a tool whose body is *answer*."""

    @safe_tool
    async def ivy_probe():
        return answer()

    app = FastMCP("probe")
    app.tool(structured_output=False)(ivy_probe)
    return await app.call_tool("ivy_probe", {})


def _errors_counted() -> int:
    """How many calls of the tool of :func:`_reply_of` the server counts as failed."""
    metrics = get_tool_metrics().get("ivy_probe")
    return metrics.error_count if metrics else 0


def _raising(error: BaseException) -> Callable[[], Any]:
    def body() -> Any:
        raise error

    return body


@pytest.mark.parametrize(
    ("error", "status", "reason"),
    [
        (ValueError("boom"), oc.ERROR, "internal_error"),
        (RuntimeError("boom"), oc.ERROR, "internal_error"),
        (RecursionError("boom"), oc.ERROR, "internal_error"),
        (ValueError("cancel scope"), oc.ERROR, "internal_error"),
        (TimeoutError(), oc.INCOMPLETE, "timeout"),
        (asyncio.CancelledError(), oc.INCOMPLETE, "cancelled"),
        (RuntimeError("Cancel scope mismatch"), oc.INCOMPLETE, "aborted"),
    ],
    ids=[
        "error",
        "runtime-error",
        "recursion-error",
        "an-error-that-names-the-scope",
        "timeout",
        "cancelled",
        "cancel-scope",
    ],
)
async def test_a_tool_that_raises_still_opens_with_an_outcome(
    error: BaseException, status: str, reason: str
) -> None:
    counted = _errors_counted()
    reply = await _reply_of(_raising(error))

    assert _errors_counted() == counted + 1
    outcome = oc.parse_reply_header(_text(reply))["outcome"]
    assert reply.isError is True
    assert (outcome["status"], outcome["reason"]) == (status, reason)


async def test_text_that_is_no_json_opens_with_an_outcome() -> None:
    reply = await _reply_of(lambda: "plain words")

    assert oc.parse_reply_header(_text(reply))["outcome"]["status"] == oc.PASS
    assert _text(reply).endswith("\n\nplain words")


# --- the answers that carry no outcome: when one gains it, its case here goes ---------


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        ("ivy_verify", {}),
        ("ivy_coverage", {"mode": "no-such-mode"}),
        ("ivy_no_such_tool", {}),
    ],
    ids=["missing", "not-allowed", "no-such-tool"],
)
async def test_a_refused_call_carries_no_outcome(
    tmp_path: Path, tool: str, arguments: dict
) -> None:
    app = get_mcp_app(str(tmp_path))

    with pytest.raises(ToolError, match=tool) as raised:
        await app.call_tool(tool, arguments)
    assert oc.parse_reply_header(str(raised.value)) is None


@pytest.mark.parametrize("result", [None, 3, ["a"]], ids=["none", "number", "list"])
async def test_a_result_neither_text_nor_dict_carries_no_outcome(result: Any) -> None:
    text = _text(await _reply_of(lambda: result))

    assert oc.parse_reply_header(text) is None
