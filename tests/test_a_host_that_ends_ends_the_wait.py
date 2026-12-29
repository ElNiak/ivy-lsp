"""A delegated call notices at once that its Language Server's process has ended.

The host is a real process, which a test ends or stops while it runs the call. A host
that only takes its time, or answers nothing for a while, is still waited for.
"""

from __future__ import annotations

import asyncio
import re
import threading
import time

import httpx
import pytest
import yaml
from mcp.types import CONNECTION_CLOSED, JSONRPCError

from ivy_lsp.infra.config import reset_config
from ivy_lsp.infra.progress import progress
from ivy_lsp.mcp import client as sidecar_client
from ivy_lsp.mcp.client import LostInFlight, call_sidecar_once
from ivy_lsp.mcp.context import ToolContext
from ivy_lsp.mcp.reply_connection import reply_reporting_client
from ivy_lsp.mcp.tools import recovery, safe_tool
from ivy_lsp.mcp.tools.iut_testing import register_iut_testing_tools
from tests.helpers.host_process import host_process
from tests.helpers.http_host import served
from tests.helpers.iut_tool import panther_root
from tests.helpers.mcp_helpers import CapturingMcp
from tests.helpers.reply import reply_header

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("clean_child_env")]

#: Far above what a test takes: a wait that lasts this long noticed nothing.
_LONG = 10.0
#: How soon an ended host must have been noticed.
_AT_ONCE = 5.0


@pytest.fixture(autouse=True)
def _plain_client(monkeypatch):
    # A budget far under the tool's own, so a wait that notices nothing still ends.
    monkeypatch.setenv("IVY_LSP_TOOL_TIMEOUT_IVY_VERIFY", str(_LONG))
    monkeypatch.setenv("IVY_LSP_DELEGATION_MARGIN", "0.5")
    # What the end of the connection to a host that stands still may take.
    monkeypatch.setenv("IVY_LSP_SIDECAR_HANDSHAKE_TIMEOUT", "3")
    reset_config()
    yield
    sidecar_client.set_sidecar_port(None)
    sidecar_client.set_sidecar_host_selection(None, None)
    reset_config()


@pytest.fixture
def host():
    with host_process() as process:
        yield process


async def _running(host, waited_for) -> asyncio.Task:
    """Start *waited_for*, and return its task once the host runs the call."""
    task = asyncio.create_task(waited_for)
    await asyncio.to_thread(host.wait_until_the_tool_runs)
    return task


def _call(port, seconds, deadline=_LONG):
    return call_sidecar_once(port, "ivy_verify", {"timeout": seconds}, deadline)


async def test_a_host_that_ends_while_it_runs_the_call_ends_the_wait(host, caplog):
    task = await _running(host, _call(host.port, _LONG))
    ended_at = time.monotonic()
    host.end()
    lost = await task

    assert time.monotonic() - ended_at < _AT_ONCE
    assert isinstance(lost, LostInFlight)
    assert lost.timed_out is False
    assert lost.host_ended is True
    # The connection broke here, and the cause names how.
    assert re.search(
        r"the server closed the connection before its reply \(\w+Error: ", lost.cause
    )
    assert f"; nothing serves port {host.port} any more)" in caplog.text


async def test_the_answer_says_that_the_engine_ended(host):
    """Through the tool's wrapper: a run that died, and no second run here."""
    ran_here = []

    async def ivy_verify(timeout: float = 120.0) -> dict:
        ran_here.append(timeout)
        return {"success": True}

    sidecar_client.set_sidecar_port(host.port)
    # The host holds no workspace, as this server does: a call is sent.
    sidecar_client.set_sidecar_host_selection(host.port, {"group": None, "layers": []})
    task = await _running(host, safe_tool(ivy_verify)(timeout=_LONG))
    host.end()
    ended_at = time.monotonic()
    header = reply_header(await task)

    assert time.monotonic() - ended_at < _AT_ONCE
    outcome = header["outcome"]
    assert (outcome["status"], outcome["reason"]) == ("INCOMPLETE", "aborted")
    assert re.fullmatch(
        r"The Ivy engine ended \d+ s into ivy_verify, so this call has no result; "
        "the same call again runs it from the start[.]",
        header["message"],
    )
    # The engine's run ended with it, so none is left to come back to.
    assert "recoverable" not in header
    assert ran_here == []
    [record] = progress.records()
    assert re.fullmatch(r"the engine ended after \d+ s", record["detail"])


def test_the_message_counts_the_seconds_of_the_call():
    said = recovery.ended_message("ivy_verify", 11.4)

    assert said.startswith("The Ivy engine ended 11 s into ivy_verify, so ")


async def _header_of_a_lost(tool: str, monkeypatch, *, host_ended: bool) -> dict:
    """The reply header of a call to *tool* whose reply was lost 3 s in."""

    async def body() -> dict:
        raise AssertionError("a call that was sent runs nowhere else")

    async def lost(_port, name, *_args, **_kwargs):
        return LostInFlight(
            tool=name, elapsed_s=3.0, cause="gone", host_ended=host_ended
        )

    body.__name__ = body.__qualname__ = tool
    monkeypatch.setattr("ivy_lsp.mcp.tools.call_sidecar_once", lost)
    sidecar_client.set_sidecar_port(1)
    sidecar_client.set_sidecar_host_selection(1, {"group": None, "layers": []})
    return reply_header(await safe_tool(body)())


#: An experiment's own folder, as a message names it.
_FOLDER = r"outputs/ivy-iut-[0-9a-f]{8}"


@pytest.mark.parametrize("tool", ["ivy_verify", "ivy_compile", "ivy_index"])
async def test_only_a_host_that_lives_may_still_be_computing(tool, monkeypatch):
    """For a tool that recovers and for one that does not."""
    ended = await _header_of_a_lost(tool, monkeypatch, host_ended=True)
    lives = await _header_of_a_lost(tool, monkeypatch, host_ended=False)

    assert (ended["outcome"]["status"], ended["outcome"]["reason"]) == (
        "INCOMPLETE",
        "aborted",
    )
    assert ended["outcome"]["partial"] is True
    assert "recoverable" not in ended
    assert lives["outcome"]["reason"] == "still_computing"
    assert lives["recoverable"] is (tool == "ivy_verify")


async def test_an_experiment_is_said_to_outlive_the_engine(monkeypatch):
    """``panther run`` outlives its engine, so a retry is no plain new start.

    It cleans up after an engine that ended in order, and goes on after a crash. The
    reason ``aborted`` would say of this tool that the run did not test the
    implementation, which nobody knows here.
    """
    header = await _header_of_a_lost("ivy_iut_test", monkeypatch, host_ended=True)

    assert header["outcome"]["reason"] == "still_computing"
    assert header["recoverable"] is False
    assert re.fullmatch(
        "The Ivy engine ended 3 s into ivy_iut_test, so this call has no result; the "
        "experiment it started may still run or be stopping[.] The experiment writes "
        f"to {_FOLDER} below the PANTHER root: look there before you make the same "
        "call again[.]",
        header["message"],
    )


async def test_a_reply_lost_on_the_way_names_the_experiments_folder(monkeypatch):
    header = await _header_of_a_lost("ivy_iut_test", monkeypatch, host_ended=False)

    assert re.fullmatch(
        "Connection to the Ivy engine was lost 3 s into ivy_iut_test; the call may "
        f"still complete on the engine[.] The experiment writes to {_FOLDER} below "
        "the PANTHER root: look there before you make the same call again[.]",
        header["message"],
    )


@pytest.mark.usefixtures("no_panther_on_path")
@pytest.mark.parametrize("own_config", [False, True], ids=["generated", "the-callers"])
async def test_a_lost_reply_names_the_folder_the_host_wrote_to(
    monkeypatch, tmp_path, own_config
):
    """The host's experiment runs, and its caller alone names the folder."""
    from mcp.server.fastmcp import FastMCP

    root, submodule = panther_root(
        tmp_path, '#!/bin/sh\ncp "$3" "$(dirname "$0")/config.yaml"\n'
    )
    ctx = ToolContext(root=str(submodule))
    host, front = FastMCP("host"), CapturingMcp()
    register_iut_testing_tools(host, ctx)
    register_iut_testing_tools(front, ctx)
    call = {"protocol": "bgp", "test_name": "t", "iut_name": "frr_bgp"}
    if own_config:
        (root / "own.yaml").write_text(yaml.dump({"tests": [{"services": {}}]}))
        call["config_path"] = str(root / "own.yaml")

    async def lost_after_the_run(port, tool, *args, **kwargs):
        assert await call_sidecar_once(port, tool, *args, **kwargs) is not None
        return LostInFlight(tool=tool, elapsed_s=3.0, cause="gone", host_ended=True)

    monkeypatch.setattr("ivy_lsp.mcp.tools.call_sidecar_once", lost_after_the_run)
    here = threading.current_thread()
    async with served(host) as port:
        monkeypatch.setattr(
            "ivy_lsp.mcp.tools.get_sidecar_port",
            lambda: port if threading.current_thread() is here else None,
        )
        selection = {"group": None, "layers": []}
        sidecar_client.set_sidecar_host_selection(port, selection)
        header = reply_header(await front.tools["ivy_iut_test"](**call))

    ran = yaml.safe_load((root / ".venv" / "bin" / "config.yaml").read_text())
    if own_config:
        assert (
            "The experiment writes to a new folder below its configuration's "
            "paths.output_dir, outputs/ when that is unset: look there "
            in header["message"]
        )
        assert "paths" not in ran
    else:
        assert f"writes to {ran['paths']['output_dir']} below" in header["message"]


async def test_a_host_that_stands_still_for_a_while_is_waited_for(host):
    task = await _running(host, _call(host.port, 1.0))
    host.stand_still()
    done, _ = await asyncio.wait({task}, timeout=2.5)
    host.go_on()

    assert not done
    assert (await task).content[0].text == "done"


async def test_a_host_that_stands_still_is_given_up_at_the_deadline(host):
    task = await _running(host, _call(host.port, 1.0, deadline=2.0))
    host.stand_still()
    try:
        lost = await asyncio.wait_for(asyncio.shield(task), _LONG)
    finally:
        host.go_on()

    assert isinstance(lost, LostInFlight) and lost.timed_out is True
    assert lost.host_ended is False


class _Served:
    """An HTTP application in the form :func:`served` takes one."""

    def __init__(self, app) -> None:
        self._app = app

    def streamable_http_app(self):
        """Return the application."""
        return self._app


def _cutting_replies(app, sent: int):
    """Return *app*, the reply to each tool call cut after *sent* bytes."""

    async def cut(scope, receive, send):
        asked = b""

        async def reading():
            nonlocal asked
            message = await receive()
            asked += message.get("body", b"")
            return message

        async def sending(message):
            if b'"tools/call"' in asked and message.get("body"):
                body = message["body"][:sent]
                message = {**message, "body": body, "more_body": False}
            await send(message)

        await app(scope, reading, sending)

    return cut


async def _cut_off(sent: int) -> LostInFlight | None:
    """Call a host that lives on, but whose reply is cut after *sent* bytes."""
    from mcp.server.fastmcp import FastMCP

    app = FastMCP("host")

    @app.tool()
    async def ivy_verify(timeout: float) -> str:
        return "done"

    async with served(_Served(_cutting_replies(app.streamable_http_app(), sent))) as p:
        return await _call(p, 0.0)


@pytest.mark.parametrize("sent", [0, 40], ids=["none-of-it", "a-part-of-it"])
async def test_a_reply_that_is_cut_off_is_lost_at_once(sent, caplog, monkeypatch):
    """The host lives on: only the connection of this one reply ended."""
    looks = []
    dial = asyncio.open_connection

    async def look(*address):
        looks.append(await dial(*address))
        return looks[-1]

    monkeypatch.setattr(asyncio, "open_connection", look)
    started_at = time.monotonic()
    lost = await _cut_off(sent)

    assert time.monotonic() - started_at < _AT_ONCE
    assert isinstance(lost, LostInFlight) and lost.timed_out is False
    assert lost.host_ended is False
    assert "the server closed the connection before its reply" in lost.cause
    assert "nothing serves port" not in caplog.text
    # The look at the port leaves no connection open.
    [(_, writer)] = looks
    assert writer.is_closing()


@pytest.mark.parametrize("silent", [False, True], ids=["another-error", "no-answer"])
async def test_a_port_that_does_not_refuse_is_no_ended_host(monkeypatch, silent):
    """Only a refusal says that nobody listens there, and the look has a bound."""

    async def look(*_address):
        if silent:
            await asyncio.sleep(60)
        raise OSError("no route to host")

    monkeypatch.setattr(asyncio, "open_connection", look)
    lost = await asyncio.wait_for(_cut_off(0), 30)

    assert isinstance(lost, LostInFlight)
    assert lost.host_ended is False


def _streaming(kind: str, said: bytes, gone: threading.Event | None = None):
    """Return an application whose every response is of *kind* and holds *said*.

    With *gone*, the response stays open until the client ends the connection, and
    sets *gone* then.
    """

    async def stream(scope, receive, send):
        if scope["type"] != "http":
            return
        headers = [(b"content-type", kind.encode())]
        await send({"type": "http.response.start", "status": 200, "headers": headers})
        body = {"type": "http.response.body", "body": said}
        await send({**body, "more_body": gone is not None})
        if gone is not None:
            while (await receive())["type"] != "http.disconnect":
                pass
            gone.set()

    return _Served(stream)


async def test_a_silent_connection_is_not_a_lost_one():
    """The client's own read limit passes as itself, and says nothing of the host."""
    silent = _streaming("text/event-stream", b": hi\n", threading.Event())
    limit = httpx.Timeout(_LONG, read=0.3)
    async with served(silent) as port:
        async with reply_reporting_client(timeout=limit) as client:
            with pytest.raises(httpx.ReadTimeout):
                # A client that passed no limit on would wait for minutes.
                asked = client.post(f"http://127.0.0.1:{port}/", json={"id": 1})
                await asyncio.wait_for(asked, _LONG)


@pytest.mark.parametrize("kind", ["text/event-stream", "Text/Event-Stream"])
async def test_each_request_of_one_client_gets_its_own_error(kind):
    """The protocol's error for a closed connection, under the request's own id."""
    async with served(_streaming(kind, b": hi\n")) as port:
        async with reply_reporting_client() as client:
            url = f"http://127.0.0.1:{port}/"
            replies = await asyncio.gather(
                *(client.post(url, json={"id": number}) for number in (1, 2))
            )

    ends = [reply.text.rpartition("data: ")[2] for reply in replies]
    errors = [JSONRPCError.model_validate_json(end) for end in ends]
    assert [error.id for error in errors] == [1, 2]
    assert {error.error.code for error in errors} == {CONNECTION_CLOSED}


@pytest.mark.parametrize(
    ("method", "kind", "message"),
    [
        ("GET", "text/event-stream", {"id": 1}),
        ("POST", "application/json", {"id": 1}),
        ("POST", "text/event-stream", {"method": "notifications/initialized"}),
    ],
    ids=["the-servers-own-stream", "a-whole-reply", "a-notification"],
)
async def test_a_stream_that_carries_no_reply_is_left_alone(method, kind, message):
    async with served(_streaming(kind, b"said")) as port:
        async with reply_reporting_client() as client:
            url = f"http://127.0.0.1:{port}/"
            response = await client.request(method, url, json=message)

    assert response.text == "said"


async def test_the_end_of_a_reply_ends_its_connection():
    """It does not wait for the end of the client, which is still open here."""
    gone = threading.Event()
    async with served(_streaming("text/event-stream", b": hi\n", gone)) as port:
        async with reply_reporting_client() as client:
            url = f"http://127.0.0.1:{port}/"
            async with client.stream("POST", url, json={"id": 1}):
                pass
            assert await asyncio.to_thread(gone.wait, _AT_ONCE)
