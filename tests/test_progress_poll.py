"""``ivy_status(mode="progress")``: the table of calls and jobs, where they run.

The poll is answered live every time, never from an earlier run. It lists every
record of this process's registry, tagged ``where`` it runs, and never the poll
itself. A process holding a sidecar host fetches the host's table with
``call_sidecar_once`` and merges it: a delegated call's own record is replaced by
the host record paired to it on ``extra.caller_call_id``, and the host's other
records are listed too. A host not read leaves this server's records, the error
and a warning.

The tool registration, the ``safe_tool`` wrapper and the registry are real; the
sidecar transport is a fake at ``call_sidecar_once``, on the delegation's path
and on the poll's.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from unittest.mock import AsyncMock, patch

import pytest
from mcp.server.lowlevel.server import request_ctx
from mcp.shared.context import RequestContext
from mcp.types import CallToolResult, RequestParams, TextContent

import ivy_lsp.mcp.tools as tools_mod
from ivy_lsp.infra.config import get_config, reset_config
from ivy_lsp.infra.observability import reset_session_logger, reset_session_pin
from ivy_lsp.infra.progress import progress
from ivy_lsp.mcp import client as sidecar_client
from ivy_lsp.mcp.client import LostInFlight
from ivy_lsp.mcp.context import ToolContext
from ivy_lsp.mcp.server import create_mcp_app
from ivy_lsp.mcp.tools import NOT_REACHED_REASON, caller_meta, safe_tool
from ivy_lsp.mcp.tools.formatters import format_tool_result
from tests.helpers.mcp_helpers import extract_text
from tests.helpers.reply import reply_text
from tests.helpers.session_rows import SESSION_ID, enable_session_rows

pytestmark = pytest.mark.unit

_PORT = 19852
_HOST = f"host {_PORT}"


@pytest.fixture(autouse=True)
def empty_registry():
    """Start and end every test with an empty table."""
    progress.clear()
    yield
    progress.clear()


@pytest.fixture
def events(monkeypatch, tmp_path):
    """Rows on, no sidecar host: a call runs here.

    Yields the workspace root, a folder holding nothing.
    """
    enable_session_rows(monkeypatch, tmp_path)
    root = tmp_path / "root"
    root.mkdir()
    monkeypatch.setenv("IVY_WORKSPACE_ROOT", str(root))
    old_route = sidecar_client.get_sidecar_route()
    sidecar_client.set_sidecar_route(None)
    sidecar_client.set_sidecar_host_session(None, None)
    sidecar_client.set_sidecar_host_selection(None, None)
    yield root
    sidecar_client.set_sidecar_route(old_route)
    sidecar_client.set_sidecar_host_session(None, None)
    sidecar_client.set_sidecar_host_selection(None, None)
    reset_session_logger()
    reset_session_pin()


@pytest.fixture
def held_host(events):
    """This session's own Language Server on ``_PORT``, holding no workspace.

    The caller holds none either, so a call is sent.
    """
    sidecar_client.set_sidecar_route((_PORT, sidecar_client.ROUTE_OWN))
    sidecar_client.set_sidecar_host_session(_PORT, "host-session")
    sidecar_client.set_sidecar_host_selection(_PORT, {"group": None, "layers": []})
    return events


@pytest.fixture
def app(events):
    """The registered tools, over a context holding no workspace."""
    return create_mcp_app(ToolContext(root=str(events), staging_dir=None))


def _tool(name: str, body, ctx=None):
    """*body* wrapped by ``safe_tool`` under the tool name *name*."""
    body.__name__ = name
    body.__qualname__ = name
    return safe_tool(body, ctx=ctx)


async def _until(predicate, timeout: float = 5.0) -> None:
    """Yield to the loop until *predicate* holds, or fail after *timeout*."""
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("the condition never held")
        await asyncio.sleep(0.005)


async def _poll(app, **args) -> dict:
    """``ivy_status(mode="progress")`` through the registered tool: its raw answer."""
    result = await app.call_tool("ivy_status", {"mode": "progress", **args})
    return json.loads(extract_text(result))


def _rows(answer: dict, name: str) -> list[dict]:
    """The answer's records of *name*."""
    return [row for row in answer["records"] if row["name"] == name]


def _record_phases(monkeypatch) -> dict[str, list[str]]:
    """Watch the registry: every phase each record takes, in order, once each.

    Read back from the record after each ``begin``, ``update`` and ``finish``,
    so a call the registry ignores (a second finish) adds nothing.
    """
    phases: dict[str, list[str]] = {}

    def watched(method):
        def spy(record_id, *args, **kwargs):
            out = method(record_id, *args, **kwargs)
            view = progress.get(record_id)
            seen = phases.setdefault(record_id, [])
            if view is not None and (not seen or seen[-1] != view["phase"]):
                seen.append(view["phase"])
            return out

        return spy

    for name in ("begin", "update", "finish"):
        monkeypatch.setattr(progress, name, watched(getattr(progress, name)))
    return phases


def _ids_of(name: str) -> list[str]:
    """The ids of every record of *name* the registry holds."""
    return [view["id"] for view in progress.records() if view["name"] == name]


async def _as_a_host(app, kwargs: dict, meta: dict) -> dict:
    """Run the real ``ivy_status`` as a host runs a call a delegator sent it.

    The request carries the delegator's ``_meta``; it runs in a task of its
    own, so the request context never reaches the caller's.
    """

    async def run() -> dict:
        request_ctx.set(
            RequestContext(
                request_id=1,
                meta=RequestParams.Meta.model_validate(meta),
                session=None,
                lifespan_context=None,
                request=object(),
            )
        )
        return json.loads(extract_text(await app.call_tool("ivy_status", kwargs)))

    return await asyncio.create_task(run())


def _host_row(
    record_id: str,
    name: str,
    *,
    kind: str = "call",
    phase: str = "running",
    detail: str | None = None,
    caller: str | None = None,
    session: str = SESSION_ID,
) -> dict:
    """A record as a host answers it: a poll view the host tags as its own."""
    extra = (
        {} if caller is None else {"caller_call_id": caller, "caller_session": session}
    )
    return {
        "id": record_id,
        "kind": kind,
        "name": name,
        "phase": phase,
        "detail": detail,
        "started_at": "2026-11-09T12:00:00+00:00",
        "elapsed_s": 3.0,
        "budget_s": 120.0,
        "budget_remaining_s": 117.0,
        "extra": extra,
        "where": "this server",
    }


class _FakeHost:
    """The sidecar transport: holds each delegated call, answers the table fetch.

    Attributes:
        table: Builds the host's records from this fake, at each fetch.
        sent: The call id each delegated call named in its ``_meta``, in order.
        fetches: ``(tool, kwargs, deadline, meta)`` of each fetch of the table.
        release: Set to let every held delegated call return.
    """

    def __init__(self, table) -> None:
        self.table = table
        self.sent: list[str] = []
        self.fetches: list[tuple] = []
        self.release = asyncio.Event()

    async def __call__(self, port, tool, kwargs, deadline, meta=None):
        if tool == "ivy_status":
            self.fetches.append((tool, kwargs, deadline, meta))
            data = {
                "success": True,
                "records": self.table(self),
                "host": None,
                "retention_s": 900.0,
                "mode": "progress",
            }
            return CallToolResult(
                content=[TextContent(type="text", text="## Progress")],
                structuredContent=data,
            )
        self.sent.append(meta[caller_meta.META_KEY]["call_id"])
        await self.release.wait()
        return CallToolResult(content=[TextContent(type="text", text="done")])

    @property
    def poll_id(self) -> str:
        """The call id the latest table fetch named as its caller."""
        meta = self.fetches[-1][3]
        return meta[caller_meta.META_KEY]["call_id"]


@contextlib.contextmanager
def _transport(fake):
    """*fake* as the transport of a delegated call and of the poll's fetch."""
    with (
        patch("ivy_lsp.mcp.tools.call_sidecar_once", new=fake),
        patch("ivy_lsp.mcp.client.call_sidecar_once", new=fake),
    ):
        yield fake


# --- 1. this server's own table ----------------------------------------------


async def test_a_poll_lists_this_servers_calls_and_jobs_and_never_itself(app):
    entered, release = asyncio.Event(), asyncio.Event()

    async def finished(timeout: float = 120.0):
        return {"success": True}

    async def running(timeout: float = 120.0):
        entered.set()
        await release.wait()
        return {"success": True}

    await _tool("ivy_probe_finished", finished)()
    task = asyncio.create_task(_tool("ivy_probe_running", running)())
    progress.begin("semantic_model", "job", "semantic_model", detail="file 3 of 9")
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        answer = await _poll(app)
    finally:
        release.set()
        await task

    assert answer["mode"] == "progress"
    assert answer["host"] is None
    assert answer["retention_s"] == 900.0
    assert "warnings" not in answer
    by_name = {row["name"]: row for row in answer["records"]}
    assert set(by_name) == {"ivy_probe_finished", "ivy_probe_running", "semantic_model"}
    assert {row["where"] for row in answer["records"]} == {"this server"}
    running_row = by_name["ivy_probe_running"]
    assert (running_row["kind"], running_row["phase"]) == ("call", "running")
    assert running_row["budget_remaining_s"] is not None
    assert by_name["ivy_probe_finished"]["phase"] == "done"
    job = by_name["semantic_model"]
    assert (job["kind"], job["phase"], job["detail"]) == (
        "job",
        "running",
        "file 3 of 9",
    )
    # In flight first: the call that finished, though it started first, is last.
    assert answer["records"][-1]["name"] == "ivy_probe_finished"
    # The poll ran as a call with a record of its own, and left it out.
    assert [view["name"] for view in progress.records()].count("ivy_status") == 1


# --- 2. a delegated call appears once, with the host's phase -------------------


async def test_a_delegated_call_is_listed_once_with_the_hosts_phase(held_host, app):
    async def body(timeout: float = 120.0):
        raise AssertionError("a call sent to the host never runs here")

    def table(host):
        return [
            _host_row(
                "ivy_probe_sent-host",
                "ivy_probe_sent",
                phase="queued",
                detail="waiting for a concurrency slot",
                caller=host.sent[0],
            ),
            # The host's own record of this fetch, which the poll leaves out.
            _host_row("ivy_status-host", "ivy_status", caller=host.poll_id),
        ]

    fake = _FakeHost(table)
    with _transport(fake):
        task = asyncio.create_task(_tool("ivy_probe_sent", body)())
        try:
            await _until(lambda: len(fake.sent) == 1)
            answer = await _poll(app)
        finally:
            fake.release.set()
            await task

    [row] = _rows(answer, "ivy_probe_sent")
    assert (row["where"], row["id"], row["phase"], row["detail"]) == (
        _HOST,
        "ivy_probe_sent-host",
        "queued",
        "waiting for a concurrency slot",
    )
    assert row["extra"]["caller_call_id"] == fake.sent[0]
    assert _rows(answer, "ivy_status") == []
    assert answer["host"] == {"port": _PORT, "route": "own", "error": None}
    assert "warnings" not in answer

    # The fetch asked the host for its own table, named the poll as its caller
    # and waited inside the poll's budget.
    [(tool, kwargs, deadline, meta)] = fake.fetches
    assert (tool, kwargs) == ("ivy_status", {"mode": "progress"})
    [poll] = [view for view in progress.records() if view["name"] == "ivy_status"]
    assert meta[caller_meta.META_KEY] == {
        "call_id": poll["id"],
        "session_id": SESSION_ID,
    }
    assert 0 < deadline < get_config().effective_tool_timeout("ivy_status")


# --- 3. two identical calls sent at once ---------------------------------------


async def test_two_identical_calls_sent_at_once_are_two_rows_each_paired_by_its_id(
    held_host, app
):
    async def body(relative_path: str, timeout: float = 120.0):
        raise AssertionError("a call sent to the host never runs here")

    def table(host):
        return [
            _host_row(
                f"ivy_probe_twin-host-{n}",
                "ivy_probe_twin",
                detail=f"isolate {n} of 2",
                caller=caller,
            )
            for n, caller in enumerate(host.sent, start=1)
        ]

    fake = _FakeHost(table)
    twin = _tool("ivy_probe_twin", body)
    with _transport(fake):
        tasks = [asyncio.create_task(twin(relative_path="a.ivy")) for _ in range(2)]
        try:
            await _until(lambda: len(fake.sent) == 2)
            answer = await _poll(app)
        finally:
            fake.release.set()
            await asyncio.gather(*tasks)

    assert len(set(fake.sent)) == 2
    rows = _rows(answer, "ivy_probe_twin")
    assert len(rows) == 2
    assert {row["where"] for row in rows} == {_HOST}
    assert {row["extra"]["caller_call_id"]: row["detail"] for row in rows} == {
        fake.sent[0]: "isolate 1 of 2",
        fake.sent[1]: "isolate 2 of 2",
    }


# --- 4. the host's other records -----------------------------------------------


async def test_the_hosts_other_records_are_listed_and_a_job_once_per_process(
    held_host, app
):
    progress.begin("semantic_model", "job", "semantic_model", detail="file 3 of 9")

    def table(host):
        return [
            _host_row(
                "semantic_model",
                "semantic_model",
                kind="job",
                phase="queued",
                detail="waiting for the build lock",
            ),
            _host_row(
                "ivy_verify-host-7",
                "ivy_verify",
                caller="ivy_verify-elsewhere-1",
                session="another-session",
            ),
        ]

    with _transport(_FakeHost(table)):
        answer = await _poll(app)

    jobs = _rows(answer, "semantic_model")
    assert sorted((row["where"], row["phase"]) for row in jobs) == [
        (_HOST, "queued"),
        ("this server", "running"),
    ]
    [other] = _rows(answer, "ivy_verify")
    assert (other["where"], other["id"]) == (_HOST, "ivy_verify-host-7")
    assert other["extra"]["caller_session"] == "another-session"
    assert answer["host"]["error"] is None


# --- 5. a host not read --------------------------------------------------------


_LOST = LostInFlight(
    tool="ivy_status", elapsed_s=2.0, cause="RemoteProtocolError: peer closed"
)
_NO_TABLE = CallToolResult(
    content=[TextContent(type="text", text="**Error** -- Invalid 'mode'")],
    structuredContent={"success": False, "message": "Invalid 'mode'"},
    isError=True,
)


@pytest.mark.parametrize(
    ("reply", "error"),
    [
        (None, NOT_REACHED_REASON),
        (_LOST, "no answer: RemoteProtocolError: peer closed"),
        (_NO_TABLE, "the host answered with no progress table: Invalid 'mode'"),
    ],
    ids=["not-reached", "lost-in-flight", "no-table"],
)
async def test_a_host_not_read_leaves_this_servers_records_and_says_why(
    held_host, app, reply, error
):
    progress.begin("requirement_graph", "job", "requirement_graph")

    async def answer_with(*_args, **_kwargs):
        return reply

    with patch("ivy_lsp.mcp.client.call_sidecar_once", new=answer_with):
        answer = await _poll(app)

    assert [(row["name"], row["where"]) for row in answer["records"]] == [
        ("requirement_graph", "this server")
    ]
    assert answer["host"] == {"port": _PORT, "route": "own", "error": error}
    assert answer["warnings"] == [
        f"The host on port {_PORT} was not read ({error}); only this server's "
        "records are listed."
    ]


_NOT_READ = (
    f"The host on port {_PORT} was not read ({NOT_REACHED_REASON}); only this "
    "server's records are listed."
)


async def test_a_poll_whose_host_was_not_read_says_so_in_its_message(
    held_host, app, monkeypatch
):
    """Never a clean PASS with the host's error in the body only; and said once.

    The header's Message row states it, so the body repeats it as no warning.
    """
    monkeypatch.delenv("IVY_LSP_RAW_JSON", raising=False)
    reset_config()
    not_reached = AsyncMock(return_value=None)
    with patch("ivy_lsp.mcp.client.call_sidecar_once", new=not_reached):
        text = reply_text(await app.call_tool("ivy_status", {"mode": "progress"}))

    assert "**Outcome**: PASS" in text
    assert f"**Message**: {_NOT_READ}" in text
    assert text.count(_NOT_READ) == 1


async def test_a_poll_by_id_whose_host_was_not_read_says_it_once(
    held_host, app, monkeypatch
):
    """The joined message holds the host's sentence, so no warning repeats it."""
    monkeypatch.delenv("IVY_LSP_RAW_JSON", raising=False)
    reset_config()
    not_reached = AsyncMock(return_value=None)
    with patch("ivy_lsp.mcp.client.call_sidecar_once", new=not_reached):
        text = reply_text(
            await app.call_tool(
                "ivy_status", {"mode": "progress", "call_id": "ivy_verify-9-9"}
            )
        )

    assert f"**Message**: {_NOT_READ} No record of id 'ivy_verify-9-9'" in text
    assert text.count(_NOT_READ) == 1


def test_a_warning_the_message_does_not_hold_still_renders():
    data = {
        "mode": "progress",
        "success": True,
        "records": [],
        "host": None,
        "message": "No record of id 'x' is held.",
        "warnings": ["Another fact the message does not state."],
    }

    md = format_tool_result("ivy_status", data)

    assert "> **Warning**: Another fact the message does not state." in md


async def test_a_poll_by_id_whose_host_was_not_read_names_both(held_host, app):
    not_reached = AsyncMock(return_value=None)
    with patch("ivy_lsp.mcp.client.call_sidecar_once", new=not_reached):
        answer = await _poll(app, call_id="ivy_verify-9-9")

    assert answer["records"] == []
    assert answer["message"].startswith(
        f"{_NOT_READ} No record of id 'ivy_verify-9-9' is held"
    )


async def test_a_host_that_never_answers_is_cut_inside_the_budget(
    held_host, app, monkeypatch
):
    monkeypatch.setenv("IVY_LSP_TOOL_TIMEOUT_IVY_STATUS", "3")
    reset_config()
    progress.begin("requirement_graph", "job", "requirement_graph")
    cut = asyncio.Event()

    async def never(*_args, **_kwargs):
        try:
            await asyncio.sleep(3600)
        finally:
            cut.set()

    with patch("ivy_lsp.mcp.client.call_sidecar_once", new=never):
        answer = await _poll(app)

    # Inside the 3 s budget, so the runner never cut the poll itself: the
    # poll's own record ends done, where a runner's cut ends it failed with
    # timeout (and its answer would hold no table). Read from the record, not
    # from a wall clock a loaded machine moves.
    [poll] = [view for view in progress.records() if view["name"] == "ivy_status"]
    assert (poll["phase"], poll["detail"]) == ("done", None)
    assert cut.is_set()
    assert [(row["name"], row["where"]) for row in answer["records"]] == [
        ("requirement_graph", "this server")
    ]
    error = answer["host"]["error"]
    assert error.startswith("no answer within the ")
    assert error.endswith(" s left of the 3 s budget")
    assert len(answer["warnings"]) == 1


# --- 6. call_id ------------------------------------------------------------------


async def test_call_id_answers_with_the_one_record_by_its_id_or_its_callers(
    held_host, app
):
    progress.begin(
        "ivy_probe_sent-1",
        "call",
        "ivy_probe_sent",
        detail=f"delegated to the LSP sidecar (port {_PORT}, own)",
        extra={"port": _PORT, "route": "own"},
    )
    progress.begin("requirement_graph", "job", "requirement_graph")

    def table(host):
        return [
            _host_row(
                "ivy_probe_sent-host",
                "ivy_probe_sent",
                phase="reporting",
                caller="ivy_probe_sent-1",
            )
        ]

    with _transport(_FakeHost(table)):
        by_own_id = await _poll(app, call_id="requirement_graph")
        by_caller = await _poll(app, call_id="ivy_probe_sent-1")
        by_host_id = await _poll(app, call_id="ivy_probe_sent-host")
        unknown = await _poll(app, call_id="ivy_verify-0-0")

    assert [(row["id"], row["where"]) for row in by_own_id["records"]] == [
        ("requirement_graph", "this server")
    ]
    assert [(r["id"], r["where"], r["phase"]) for r in by_caller["records"]] == [
        ("ivy_probe_sent-host", _HOST, "reporting")
    ]
    assert by_host_id["records"] == by_caller["records"]
    assert "message" not in by_own_id
    assert unknown["records"] == []
    assert unknown["message"] == (
        "No record of id 'ivy_verify-0-0' is held: a finished record is kept "
        "900 s (progress_retention); a finished ivy_status call is never listed."
    )


async def test_call_id_with_another_mode_is_refused_naming_it(app):
    result = await app.call_tool("ivy_status", {"mode": "health", "call_id": "x"})
    answer = json.loads(extract_text(result))

    assert answer["success"] is False
    assert answer["message"] == (
        "Invalid 'call_id': only mode='progress' reads it, not mode='health'."
    )


async def test_call_id_is_an_optional_documented_field_and_the_tool_stays_local(app):
    tools = {tool.name: tool for tool in await app.list_tools()}
    schema = tools["ivy_status"].inputSchema

    assert schema["properties"]["mode"]["enum"] == [
        "capabilities",
        "health",
        "progress",
    ]
    field = schema["properties"]["call_id"]
    assert "default" in field and field["default"] is None
    assert "mode=progress only" in field["description"]
    assert "call_id" not in schema.get("required", [])
    assert tools_mod.get_tool_metadata("ivy_status")["local_only"] is True
    # The one tool that takes no concurrency slot.
    slotless = [
        name
        for name, meta in tools_mod.get_tool_metadata().items()
        if meta.get("takes_no_concurrency_slot")
    ]
    assert slotless == ["ivy_status"]


# --- 7. every poll is answered live ----------------------------------------------


async def test_each_poll_is_answered_live_never_from_a_stored_result(app):
    progress.begin(
        "semantic_model",
        "job",
        "semantic_model",
        phase="queued",
        detail="waiting for the stored-index load",
    )
    first = await _poll(app)
    progress.update("semantic_model", phase="running", detail="file 1 of 4")
    second = await _poll(app)

    assert [(r["phase"], r["detail"]) for r in _rows(first, "semantic_model")] == [
        ("queued", "waiting for the stored-index load")
    ]
    assert [(r["phase"], r["detail"]) for r in _rows(second, "semantic_model")] == [
        ("running", "file 1 of 4")
    ]
    # The first poll, finished, is not listed by the second.
    assert _rows(second, "ivy_status") == []


# --- a poll never waits for a concurrency slot -------------------------------------


async def test_a_poll_takes_no_concurrency_slot_while_another_tool_still_queues(
    app, monkeypatch
):
    monkeypatch.setenv("IVY_LSP_MAX_CONCURRENT_TOOLS", "1")
    reset_config()
    phases = _record_phases(monkeypatch)
    entered, release = asyncio.Event(), asyncio.Event()

    async def holder(timeout: float = 120.0):
        entered.set()
        await release.wait()
        return {"success": True}

    async def waiter(timeout: float = 120.0):
        return {"success": True}

    held = asyncio.create_task(_tool("ivy_probe_holder", holder)())
    waiting = None
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        waiting = asyncio.create_task(_tool("ivy_probe_waiter", waiter)())
        await _until(
            lambda: any(
                view["name"] == "ivy_probe_waiter"
                and view["detail"] == "waiting for a concurrency slot"
                for view in progress.records()
            )
        )
        started = time.monotonic()
        answer = await _poll(app)
        took = time.monotonic() - started
    finally:
        release.set()
        await held
        if waiting is not None:
            await waiting

    # The one slot is held throughout, yet the poll answers well before the
    # half-budget a slot wait could take, and lists the holder; a tool that
    # takes a slot still queues for it.
    assert took < get_config().effective_tool_timeout("ivy_status") * 0.5
    [holder_row] = _rows(answer, "ivy_probe_holder")
    assert holder_row["phase"] == "running"
    [waiter_row] = _rows(answer, "ivy_probe_waiter")
    assert (waiter_row["phase"], waiter_row["detail"]) == (
        "queued",
        "waiting for a concurrency slot",
    )
    [poll_id] = _ids_of("ivy_status")
    assert phases[poll_id] == ["running", "reporting", "done"]
    [waiter_id] = _ids_of("ivy_probe_waiter")
    assert phases[waiter_id] == ["queued", "running", "reporting", "done"]


async def test_the_hosts_run_of_the_fetch_takes_no_concurrency_slot_either(
    held_host, app, monkeypatch
):
    monkeypatch.setenv("IVY_LSP_MAX_CONCURRENT_TOOLS", "1")
    reset_config()
    phases = _record_phases(monkeypatch)
    entered, release = asyncio.Event(), asyncio.Event()

    async def holder(timeout: float = 120.0):
        entered.set()
        await release.wait()
        return {"success": True}

    async def host(port, tool, kwargs, deadline, meta=None):
        # The real tool answers the fetch as a host does: under the poll's
        # _meta, and holding no sidecar of its own.
        route = sidecar_client.get_sidecar_route()
        sidecar_client.set_sidecar_route(None)
        try:
            data = await _as_a_host(app, kwargs, meta)
        finally:
            sidecar_client.set_sidecar_route(route)
        return CallToolResult(
            content=[TextContent(type="text", text="## Progress")],
            structuredContent=data,
        )

    # The holder's host is not reached, so it runs here and holds the one slot.
    not_sent = AsyncMock(return_value=None)
    with (
        patch("ivy_lsp.mcp.tools.call_sidecar_once", new=not_sent),
        patch("ivy_lsp.mcp.client.call_sidecar_once", new=host),
    ):
        held = asyncio.create_task(_tool("ivy_probe_holder", holder)())
        try:
            await asyncio.wait_for(entered.wait(), timeout=5)
            started = time.monotonic()
            answer = await _poll(app)
            took = time.monotonic() - started
        finally:
            release.set()
            await held

    assert took < get_config().effective_tool_timeout("ivy_status") * 0.5
    assert answer["host"] == {"port": _PORT, "route": "own", "error": None}
    # The fake host reads this process's own registry, so the holder's one
    # record also reaches the merge from this side, unpaired (it names no
    # caller_call_id): an artifact of the in-process host, which no production
    # host shares. Only the host's row is the answer pinned here.
    [held_row] = [
        row for row in _rows(answer, "ivy_probe_holder") if row["where"] == _HOST
    ]
    assert held_row["phase"] == "running"
    # The delegator's poll and the host's run of its fetch: neither queued.
    polls = _ids_of("ivy_status")
    assert len(polls) == 2
    assert [phases[poll_id] for poll_id in polls] == [
        ["running", "reporting", "done"],
        ["running", "reporting", "done"],
    ]


# --- finished ivy_status calls are left out ----------------------------------------


async def test_an_empty_answer_says_a_finished_poll_is_never_listed(app):
    """A poll that really ran, finished seconds ago, is never found by its id."""
    await _poll(app)
    [earlier] = _ids_of("ivy_status")
    assert progress.get(earlier)["phase"] == "done"

    answer = await _poll(app, call_id=earlier)

    assert answer["records"] == []
    assert answer["message"] == (
        f"No record of id {earlier!r} is held: a finished record is kept 900 s "
        "(progress_retention); a finished ivy_status call is never listed."
    )


async def test_finished_ivy_status_calls_are_left_out_on_both_sides(held_host, app):
    earlier: list[str] = []

    def table(host):
        if not earlier:
            return []
        return [
            # The host's record of the first poll's fetch: finished, and
            # paired to the first poll's own (finished) record.
            _host_row(
                "ivy_status-host-1", "ivy_status", phase="done", caller=earlier[0]
            ),
            # Another session's poll, still running on the host.
            _host_row(
                "ivy_status-host-2",
                "ivy_status",
                caller="ivy_status-elsewhere-1",
                session="another-session",
            ),
        ]

    fake = _FakeHost(table)
    with _transport(fake):
        await _poll(app)
        earlier.append(fake.poll_id)
        answer = await _poll(app)
        by_earlier = await _poll(app, call_id=earlier[0])

    assert [
        (row["id"], row["where"], row["phase"]) for row in _rows(answer, "ivy_status")
    ] == [("ivy_status-host-2", _HOST, "running")]
    assert by_earlier["records"] == []
    assert by_earlier["message"].startswith(f"No record of id {earlier[0]!r} is held")


# --- 8. the formatter and the instructions ---------------------------------------


def test_the_formatter_renders_one_table_row_per_record():
    long_query = "x" * 100
    data = {
        "mode": "progress",
        "success": True,
        "records": [
            {
                **_host_row("ivy_verify-1", "ivy_verify", detail="isolate 3 of 16"),
                "extra": {"args": {"relative_path": "a.ivy", "timeout": 120}},
            },
            {
                **_host_row(
                    "semantic_model", "semantic_model", kind="job", phase="queued"
                ),
                "where": _HOST,
                "budget_remaining_s": None,
            },
            {
                **_host_row("ivy_search-1", "ivy_search"),
                "extra": {"args": {"query": long_query}},
            },
        ],
        "host": {"port": _PORT, "route": "own", "error": None},
        "retention_s": 900.0,
    }

    md = format_tool_result("ivy_status", data)

    assert (
        "| Where | Id | Name | Args | Phase | Detail | Elapsed | Budget left | Notes |"
        in md
    )
    assert (
        "| this server | `ivy_verify-1` | ivy_verify | relative_path=a.ivy; "
        "timeout=120 | running | isolate 3 of 16 | 3.0 s | 117.0 s | — |"
    ) in md
    # A job carries no argument summary.
    assert (
        f"| {_HOST} | `semantic_model` | semantic_model | — | queued | — | 3.0 s | — |"
        in md
    )
    # A long summary is clipped in its cell.
    clipped_args = f"query={long_query}"[:60] + "…"
    assert f"| `ivy_search-1` | ivy_search | {clipped_args} | running |" in md
    assert f"**Host**: port {_PORT} (own), read" in md
    assert "**Retention**: 900 s" in md


def test_the_formatter_says_the_host_was_not_read_and_why():
    warning = f"The host on port {_PORT} was not read ({NOT_REACHED_REASON})."
    data = {
        "mode": "progress",
        "success": True,
        "records": [],
        "host": {"port": _PORT, "route": "own", "error": NOT_REACHED_REASON},
        "retention_s": 900.0,
        "warnings": [warning],
    }

    md = format_tool_result("ivy_status", data)

    assert "No record is held." in md
    assert f"**Host**: port {_PORT} (own), not read: {NOT_REACHED_REASON}" in md
    assert f"> **Warning**: {warning}" in md


async def test_a_poll_renders_through_the_reply_path_as_a_table(app, monkeypatch):
    """The path a real poll takes: no raw JSON, so shaping, formatter, cut, header."""
    monkeypatch.delenv("IVY_LSP_RAW_JSON", raising=False)
    reset_config()
    progress.begin("semantic_model", "job", "semantic_model", detail="file 3 of 9")

    text = extract_text(await app.call_tool("ivy_status", {"mode": "progress"}))

    assert "**Outcome**: PASS" in text
    assert "## Progress" in text
    assert (
        "| Where | Id | Name | Args | Phase | Detail | Elapsed | Budget left | Notes |"
        in text
    )
    assert (
        "| this server | `semantic_model` | semantic_model | — | running | "
        "file 3 of 9 |"
    ) in text
    assert "**Host**: none held" in text


@pytest.mark.parametrize(
    ("extra", "notes"),
    [
        pytest.param(
            {"recovered_from": "ivy_search-1-2"},
            "recovered from ivy_search-1-2",
            id="recovered_from",
        ),
        pytest.param(
            {"caller_call_id": "ivy_verify-3-4", "caller_session": "s"},
            "for ivy_verify-3-4",
            id="caller_call_id",
        ),
        pytest.param(
            {"delegation": "not_sent", "delegation_reason": NOT_REACHED_REASON},
            f"not sent: {NOT_REACHED_REASON}",
            id="delegation_reason",
        ),
        pytest.param({"cache_hit": True}, "cache hit", id="cache_hit"),
        pytest.param({"superseded": True}, "superseded", id="superseded"),
        pytest.param({"deadline_passed": True}, "deadline passed", id="deadline"),
        pytest.param({"queued_s": 2.5}, "queued 2.5 s", id="queued_s"),
        pytest.param({"staging": "flat"}, "—", id="none applies"),
    ],
)
async def test_a_polls_notes_cell_shows_each_recorded_fact(
    app, monkeypatch, extra, notes
):
    """On stdio the table is the whole reply: each ``extra`` fact reaches its reader.

    Before the Notes cell, a recovered call, a not-sent call, a
    compile cache hit and a build past its deadline read as ordinary rows.
    """
    monkeypatch.delenv("IVY_LSP_RAW_JSON", raising=False)
    reset_config()
    progress.begin("probe-1", "job", "probe", extra=extra)

    text = reply_text(await app.call_tool("ivy_status", {"mode": "progress"}))

    [row] = [line for line in text.splitlines() if "`probe-1`" in line]
    cells = [cell.strip() for cell in row.strip().strip("|").split("|")]
    assert cells[:6] == ["this server", "`probe-1`", "probe", "—", "running", "—"]
    # Elapsed, Budget left, then Notes: the ninth and last cell.
    assert len(cells) == 9
    assert cells[-1] == notes


def test_the_notes_cell_joins_its_facts_in_one_fixed_order():
    record = {
        **_host_row("compile:a.ivy", "compile", kind="job", phase="done"),
        "extra": {
            "queued_s": 0.4,
            "cache_hit": True,
            "caller_call_id": "ivy_compile-5-6",
            "recovered_from": "ivy_compile-1-2",
        },
    }
    data = {"mode": "progress", "success": True, "records": [record], "host": None}

    md = format_tool_result("ivy_status", data)

    assert (
        "| recovered from ivy_compile-1-2; for ivy_compile-5-6; cache hit; "
        "queued 0.4 s |"
    ) in md


def test_the_instructions_name_the_progress_mode(app):
    assert "ivy_status (mode: capabilities|health|progress)" in app.instructions
