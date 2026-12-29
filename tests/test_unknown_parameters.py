"""A call that names a parameter its tool does not have is refused, and nothing runs.

The MCP library ignores such a parameter. A call asked ``ivy_index`` for a check with a
``mode`` that it does not have, and it built an index for half an hour.

A call that another of our servers passes on is exempt, unless it is one of
``ivy_index``. It carries every parameter that server's version of the tool has, so a
newer one would be refused for each parameter an older host lacks.
"""

from __future__ import annotations

import threading

import pytest
from mcp.shared.memory import create_connected_server_and_client_session

from ivy_lsp.infra.config import reset_config
from ivy_lsp.mcp import client as sidecar_client
from ivy_lsp.mcp.client import call_sidecar_once
from ivy_lsp.mcp.tools import get_tool_metadata, safe_tool
from ivy_lsp.mcp.tools.caller_meta import meta_for_caller
from tests.helpers.http_host import served
from tests.helpers.mcp_helpers import get_mcp_app
from tests.helpers.reply import reply_header, reply_text
from tests.helpers.session_rows import enable_session_rows, read_rows

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _as_a_client_reads_it(monkeypatch):
    monkeypatch.delenv("IVY_LSP_RAW_JSON", raising=False)
    reset_config()


@pytest.fixture
def rows(monkeypatch, tmp_path):
    """The rows this session's event file holds, read anew at each call."""
    events = enable_session_rows(monkeypatch, tmp_path)
    yield lambda: read_rows(events)
    monkeypatch.undo()
    reset_config()


@pytest.fixture
def app(tmp_path):
    """The server's whole application, over an empty workspace."""
    return get_mcp_app(str(tmp_path))


async def _answers(app, *calls):
    """What a client reads for each of *calls*, a tool's name and its arguments."""
    async with create_connected_server_and_client_session(app) as session:
        return [await session.call_tool(name, arguments) for name, arguments in calls]


async def _must_not_run(known: str = "") -> dict:
    raise AssertionError("it ran")


async def test_every_tool_refuses_a_parameter_it_does_not_have(app, rows):
    app.tool(name="ivy_of_the_future")(_must_not_run)
    async with create_connected_server_and_client_session(app) as session:
        tools = (await session.list_tools()).tools
        assert {tool.name for tool in tools} == {
            *get_tool_metadata(),
            "ivy_of_the_future",
        }
        for tool in tools:
            reply = await session.call_tool(tool.name, {"no_such_one": 1})
            header = reply_header(reply)
            outcome = header["outcome"]
            assert reply.isError, tool.name
            assert (outcome["status"], outcome["reason"]) == (
                "ERROR",
                "invalid_argument",
            ), tool.name
            assert header["message"] == (
                f"{tool.name} has no parameter 'no_such_one'; nothing was run. It "
                f"takes: {', '.join(tool.inputSchema['properties'])}. If your tool "
                "list names it, that list is not this server's: load it again."
            )
    ends = [row for row in rows() if row["event_type"] == "call_end"]
    assert [row["name"] for row in ends] == [tool.name for tool in tools]
    assert {row["status"] for row in ends} == {"refused"}
    assert ends[0]["payload"]["reason"] == "unknown_parameter"


@pytest.mark.parametrize(
    "tool, arguments, named",
    [
        # A question the tool cannot answer, asked of a tool that builds.
        ("ivy_index", {"protocol": "q", "mode": "check"}, "no parameter 'mode'"),
        (
            "ivy_verify",
            {"relative_path": "a.ivy", "isolat": "x"},
            "no parameter 'isolat' (did you mean 'isolate'?)",
        ),
        (
            "ivy_rfc",
            {"numbr": "9000", "zz": 1, "sction": "4"},
            "no parameters 'numbr' (did you mean 'number'?), 'zz' and "
            "'sction' (did you mean 'section'?)",
        ),
        ("ivy_status", {"z" * 5000: 1}, f"no parameter '{'z' * 80}…'"),
    ],
)
async def test_the_refusal_names_each_wrong_one_and_the_nearest_right_one(
    app, tool, arguments, named
):
    [reply] = await _answers(app, (tool, arguments))
    assert reply_header(reply)["message"].startswith(
        f"{tool} has {named}; nothing was run. It takes: "
    )


async def test_the_log_repeats_no_long_name_whole(app, caplog):
    """Of a refused call, and of one that another server passes on."""
    caplog.set_level("INFO", logger="ivy_lsp")
    long_one = {"mode": "progress", "z" * 5000: 1}
    await _answers(app, ("ivy_status", long_one))
    async with served(app) as port:
        meta = meta_for_caller("a-call", "a-session")
        await call_sidecar_once(port, "ivy_status", long_one, 20.0, meta=meta)
    told = [text for text in caplog.messages if "zzz" in text]
    assert [text.split(":")[0] for text in told] == [
        "[TOOL-SKIP] ivy_status",
        "ivy_status",
    ]
    assert all(f"['{'z' * 80}…']" in text for text in told)


async def test_a_call_with_the_tools_own_parameters_runs(app):
    [reply] = await _answers(app, ("ivy_status", {"mode": "progress"}))
    assert not reply.isError
    assert "has no parameter" not in reply_text(reply)


async def test_a_tool_that_is_not_there_is_still_named_as_such(app):
    [reply] = await _answers(app, ("ivy_nothing", {"zz": 1}))
    assert reply_text(reply) == "Unknown tool: ivy_nothing"


async def test_a_call_over_http_from_no_server_of_ours_is_refused(app):
    """Its reply carries the whole result, as every one on this way does."""
    async with served(app) as port:
        reply = await call_sidecar_once(port, "ivy_status", {"zz": 1}, 20.0)
    assert reply.isError
    assert reply.structuredContent["outcome"]["reason"] == "invalid_argument"


_NEWER = "the engine that ran this call is another version than this server's"


async def _passed_on_to(app, monkeypatch, tool, **arguments):
    """The reply of a server whose own version of a tool, *tool*, asks *app* for it."""
    here = threading.current_thread()
    async with served(app) as port:
        # The host runs in this process too, and passes the call on to nobody.
        monkeypatch.setattr(
            "ivy_lsp.mcp.tools.get_sidecar_port",
            lambda: port if threading.current_thread() is here else None,
        )
        sidecar_client.set_sidecar_host_selection(port, {"group": None, "layers": []})
        try:
            return await safe_tool(tool)(**arguments)
        finally:
            sidecar_client.set_sidecar_host_selection(None, None)


async def test_a_call_a_newer_server_passes_on_runs_and_names_what_was_left_out(
    app, monkeypatch
):
    """Every parameter of the newer tool is sent, also one that was not given."""

    async def ivy_manifest(
        mode: str = "info", newer: str = "", newest: int = 0
    ) -> dict:
        raise AssertionError("it ran here")

    reply = await _passed_on_to(
        app, monkeypatch, ivy_manifest, mode="info", newer="", newest=3
    )
    assert not reply.isError, reply_text(reply)
    assert reply_text(reply).count(_NEWER) == 1
    assert (
        "ivy_manifest ran without 'newer' and 'newest': "
        f"{_NEWER} and does not have them."
    ) in reply_text(reply)


async def test_an_index_build_is_refused_for_what_another_server_passes_on(
    app, monkeypatch, tmp_path
):
    """What the host lacks can be what makes the call a question and no build."""
    folder = tmp_path / "protocol-testing/q"
    folder.mkdir(parents=True)
    (folder / "q.ivy").write_text("#lang ivy1.7\n")

    async def ivy_index(protocol: str = "all", check_only: bool = False) -> dict:
        raise AssertionError(f"it ran here: {protocol}, {check_only}")

    reply = await _passed_on_to(
        app, monkeypatch, ivy_index, protocol="q", check_only=True
    )
    outcome = reply_header(reply)["outcome"]
    assert reply.isError
    assert (outcome["status"], outcome["reason"]) == ("ERROR", "invalid_argument")
    assert reply_header(reply)["message"] == (
        "ivy_index was not run: the server that passed this call on sent 'check_only', "
        "which this engine's ivy_index does not have, and without it the call could "
        "start a build that nobody asked for. Restart the older of the two servers, "
        "or move its engine pin."
    )
    assert not (folder / ".ivy-index").exists()


@pytest.mark.parametrize("raw_json", ["0", "1"])
async def test_the_host_says_what_it_left_out_of_a_call_passed_on(
    app, monkeypatch, caplog, raw_json
):
    """Its log does so too: a host set to raw JSON sends the text alone."""
    monkeypatch.setenv("IVY_LSP_RAW_JSON", raw_json)
    reset_config()
    caplog.set_level("WARNING", logger="ivy_lsp")
    async with served(app) as port:
        reply = await call_sidecar_once(
            port,
            "ivy_status",
            {"mode": "progress", "newer": 1},
            20.0,
            meta=meta_for_caller("a-call", "a-session"),
        )
    assert not reply.isError
    if raw_json == "0":
        assert reply.structuredContent["parameters_left_out"] == ["newer"]
    assert (
        "ivy_status: a call passed on by another server runs without ['newer']"
        in caplog.text
    )
