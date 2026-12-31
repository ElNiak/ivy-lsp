"""ivy_rfc's model half is read on the server ``ivy_coverage``'s rule picks.

A section call with ``analyze`` and an active workspace answers its RFC half in
this process. Its model half -- the section's requirements as the workspace's
model holds them, their tagged lines and test entry points, the unlisted lines
and the analysed state -- is asked of the host ``ivy_coverage`` would be sent
to: this session's own Language Server (``route`` own) or the workspace slot's
host (``route`` slot). The host reads it for the session's selection, sent in
``_meta``, and returns every list whole. This process then joins the links, the
link states and the read-back, cuts at ``max_items`` and keeps the whole result.

- A call not sent reads in this process and says why, in the delegation
  record's words; so does a host whose engine predates the model half, and a
  host that answers an error.
- A model half not back in time, or lost, withholds the block: INCOMPLETE
  ``still_computing``, never read again here.
- The host enforces the deadline the call carries, and answers late before the
  delegator stops waiting.

Each sub-call here is answered by a second app over the same tree, its
``ivy_rfc`` called as a request that arrived over HTTP with the ``_meta`` the
delegator sent.
"""

from __future__ import annotations

import asyncio
import json
import time
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from mcp.types import CallToolResult, RequestParams, TextContent

from ivy_lsp.core.indexer.workspace_indexer import DeepIndexWindow
from ivy_lsp.core.semantic.readback import ReadbackRecord, save_readbacks, witness_hash
from ivy_lsp.core.workspace.active_workspace import ActiveWorkspace, selection_summary
from ivy_lsp.infra.config import get_config, reset_config
from ivy_lsp.infra.observability.session import (
    pin_session_id,
    reset_session_logger,
    reset_session_pin,
)
from ivy_lsp.infra.progress import progress
from ivy_lsp.mcp import client as sidecar_client
from ivy_lsp.mcp import outcome as _outcome
from ivy_lsp.mcp.tools import rfc_tools
from tests.helpers.bgp_section_tree import (
    BGP,
    NOTIFY,
    RFC,
    RULES,
    SUBCODE,
    SUBCODE_TEXT,
    TESTS,
    section_manifest,
)
from tests.helpers.rfc_section_call import (
    app_and_context,
    as_a_client,
    body_of,
    header_of,
    kept_result,
    preserved_store,
    rfc_4271_fetched,
    section_result,
    section_text,
    set_workspace,
    stored_section_graph,
)

pytestmark = pytest.mark.unit


def _past_the_retention() -> None:
    """Forget every finished call's record, as ``progress_retention`` does.

    Inside the retention a repeat of the same section call is answered from
    the first run's record, whose model half was read
    where that run read it; past it, the call reads again, which is what the
    tests calling this pin.
    """
    progress.clear()


def _stated(data: dict) -> list:
    """What a section reply states: its warnings, then its outcome's detail.

    The last warning is the outcome's detail, which the reply header states, so
    the result says it there once.
    """
    detail = (data.get("outcome") or {}).get("detail")
    return [*data.get("warnings", []), *([detail] if detail else [])]


_PORT = 19911
_HOST_SESSION = "host-session"
_DELEGATOR = "delegator-session"
_MARKER = "ivy-lsp/model-half"
# The event of every tagged line of the tree.
_EVENT = "before recv"

NO_SIDECAR = "no Language Server on this session's route"
NO_SELECTION = "the host states no workspace selection"
OTHER_SELECTION = "the host holds another workspace selection"
NOT_REACHED = "the sidecar was not reached before the send"
OLD_HOST = "the host's engine predates the model half"
HOST_ERROR = "the host answered an error: "

WHERE = ("route", "reason", "graph")


@pytest.fixture
def root(bgp_section_tree):
    """The bgp tree, under the name the tests here read it by."""
    return bgp_section_tree


@pytest.fixture(autouse=True)
def _no_held_host(monkeypatch, tmp_path):
    """No host is held; the event file of this process lands under *tmp_path*."""
    monkeypatch.setenv("IVY_OBSERVABILITY_ENABLED", "1")
    monkeypatch.setenv("IVY_OBSERVABILITY_DIR", str(tmp_path / "obs"))
    old = sidecar_client.get_sidecar_route()
    sidecar_client.set_sidecar_route(None)
    sidecar_client.set_sidecar_host_session(None, None)
    sidecar_client.set_sidecar_host_selection(None, None)
    sidecar_client.set_own_host_status(None)
    reset_config()
    reset_session_logger()
    reset_session_pin()
    pin_session_id(_DELEGATOR)
    yield
    sidecar_client.set_sidecar_route(old)
    sidecar_client.set_sidecar_host_session(None, None)
    sidecar_client.set_sidecar_host_selection(None, None)
    sidecar_client.set_own_host_status(None)
    reset_config()
    reset_session_logger()
    reset_session_pin()


def _hold(selection: ActiveWorkspace | None, rule: str = sidecar_client.ROUTE_OWN):
    """Hold a host on ``_PORT`` whose ``/health`` stated *selection* (None: none)."""
    sidecar_client.set_sidecar_route((_PORT, rule))
    sidecar_client.set_sidecar_host_session(_PORT, _HOST_SESSION)
    sidecar_client.set_sidecar_host_selection(
        _PORT, None if selection is None else selection_summary(selection)
    )


def _over_http(meta: dict | None) -> SimpleNamespace:
    """A FastMCP context for a request that arrived over HTTP carrying *meta*."""
    params = None if meta is None else RequestParams.Meta.model_validate(meta)
    return SimpleNamespace(
        request_context=SimpleNamespace(meta=params, request=object()),
        report_progress=AsyncMock(),
    )


def _as_sent(reply):
    """*reply* as it crosses to the delegator: a ``CallToolResult``.

    The suite returns raw JSON, so a tool function returns its dict; a host's
    reply carries that dict as its ``structuredContent``.
    """
    if isinstance(reply, CallToolResult):
        return reply
    return CallToolResult(
        content=[TextContent(type="text", text=json.dumps(reply, default=str))],
        structuredContent=reply,
        isError=False,
    )


class _Host:
    """The held host: its ``ivy_rfc`` answers each sub-call, as over HTTP.

    Args:
        app: The host's MCP app, over the same tree.
        deadline: When given, the deadline the host reads in place of the one
            the delegator sent (to make a host late without waiting 15 s).
    """

    def __init__(self, app, deadline: float | None = None):
        self.app = app
        self.deadline = deadline
        self.calls: list[SimpleNamespace] = []
        self.replies: list = []

    async def __call__(self, port, tool, kwargs, deadline, meta=None):
        self.calls.append(
            SimpleNamespace(
                port=port, tool=tool, kwargs=dict(kwargs), deadline=deadline, meta=meta
            )
        )
        sent = json.loads(json.dumps(meta))
        if self.deadline is not None and _MARKER in sent:
            sent[_MARKER]["deadline_s"] = self.deadline
        fn = self.app._tool_manager.get_tool(tool).fn
        with rfc_4271_fetched():
            # A task of its own: the host's context variables never reach the
            # delegator's, as on two processes.
            reply = _as_sent(
                await asyncio.create_task(fn(**kwargs, mcp_ctx=_over_http(sent)))
            )
        self.replies.append(reply)
        return reply


@contextmanager
def _sent_to(answer):
    """Every sub-call this process sends is answered by *answer*.

    An ``AsyncMock`` side effect awaits only a coroutine function, so a
    :class:`_Host` is called through one.
    """
    if isinstance(answer, AsyncMock):
        effect = answer
    else:

        async def effect(*args, **kwargs):
            return await answer(*args, **kwargs)

    with patch.object(sidecar_client, "call_sidecar_once", side_effect=effect) as send:
        yield send


async def _two_apps(root, *, host_group: str = "bgp"):
    """A delegator and a host over *root*, each with the stored merge, bgp set."""
    host, _host_ctx = app_and_context(root, stored_section_graph(root))
    await set_workspace(host, group=host_group)
    app, ctx = app_and_context(root, stored_section_graph(root))
    await set_workspace(app, group="bgp")
    return app, ctx, host, _host_ctx


def _block(data: dict) -> dict:
    return data["model_information"]


def _without_where(block: dict) -> dict:
    return {key: value for key, value in block.items() if key not in WHERE}


def _rows(tmp_path) -> list[dict]:
    path = tmp_path / "obs" / "sessions" / _DELEGATOR / "events.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def _late(server: str) -> tuple[str, str]:
    return (
        f"The model information is withheld: {server} did not answer within ",
        " s; it is not read again here.",
    )


def _lost(server: str) -> str:
    return (
        f"The model information is withheld: {server}'s answer was lost before it "
        "arrived; it is not read again here."
    )


def _ended(server: str) -> str:
    return (
        f"The model information is withheld: {server} ended before it answered. "
        "The same call again reads it in the MCP process."
    )


# ---------------------------------------------------------------------------
# The model half on the host
# ---------------------------------------------------------------------------


class TestTheHostAnswers:
    async def test_this_sessions_own_server_answers_route_own(self, root):
        app, _ctx, host, host_ctx = await _two_apps(root)
        _hold(host_ctx.active_workspace)
        answer = _Host(host)
        with _sent_to(answer):
            data = await section_result(app)
        block = _block(data)
        assert list(block)[:4] == ["route", "reason", "graph", "skipped_protocols"]
        assert block["route"] == "own"
        assert block["reason"] == ""
        assert block["graph"] == "language_server"
        assert block["skipped_protocols"] == []
        (call,) = answer.calls
        assert call.port == _PORT
        assert call.tool == "ivy_rfc"
        assert call.kwargs["mode"] == "section"
        assert call.kwargs["section"] == "6.3"
        assert call.kwargs["analyze"] is True

    async def test_the_workspace_slots_host_answers_route_slot(self, root):
        app, _ctx, host, host_ctx = await _two_apps(root)
        _hold(host_ctx.active_workspace, rule=sidecar_client.ROUTE_SLOT)
        with _sent_to(_Host(host)):
            block = _block(await section_result(app))
        assert block["route"] == "slot"
        assert block["reason"] == ""

    async def test_the_host_is_sent_the_sessions_whole_selection(self, root):
        app, ctx, host, host_ctx = await _two_apps(root)
        _hold(host_ctx.active_workspace)
        answer = _Host(host)
        with _sent_to(answer):
            await section_result(app)
        (call,) = answer.calls
        sent = call.meta[_MARKER]["selection"]
        ws = ctx.active_workspace
        assert sent["active_group"] == ws.active_group == "bgp"
        assert sorted(sent["active_layers"]) == sorted(ws.active_layers)
        assert sent["active_tests"] == ws.active_tests
        assert sent["granularity"] == ws.granularity

    async def test_the_host_reads_for_the_sessions_selection_not_its_own(self, root):
        # The host holds the bgp group; the session holds one test of it (same layers).
        host, host_ctx = app_and_context(root, stored_section_graph(root))
        await set_workspace(host, group="bgp")
        app, _ctx = app_and_context(root, stored_section_graph(root))
        await set_workspace(app, relative_path=TESTS[0])
        _hold(host_ctx.active_workspace)
        with _sent_to(_Host(host)):
            block = _block(await section_result(app))
        assert block["route"] == "own"
        assert block["scope_reading"]["read_as"] == "test_scope"
        assert block["selection"]["active_tests"] == [TESTS[0]]

    async def test_the_join_equals_a_local_reading_but_where_it_was_read(self, root):
        app, _ctx, host, host_ctx = await _two_apps(root)
        local = await section_result(app)
        _hold(host_ctx.active_workspace)
        _past_the_retention()
        with _sent_to(_Host(host)):
            delegated = await section_result(app)
        assert _block(delegated)["route"] == "own"
        assert _without_where(_block(delegated)) == _without_where(_block(local))
        assert [s["links"] for s in delegated["normative_statements"]] == [
            s["links"] for s in local["normative_statements"]
        ]
        assert delegated["outcome"] == local["outcome"]

    async def test_the_early_end_said_is_the_hosts_not_this_processs(self, root):
        """The host reads the test scopes, so its own deep index is the one named."""

        def ended(reread: int) -> DeepIndexWindow:
            none = frozenset()
            return DeepIndexWindow(
                run=1, open=False, files=none, attempted=none, reread=reread, of=2
            )

        app, ctx, host, host_ctx = await _two_apps(root)
        ctx.get_deep_index_window = lambda: ended(0)
        host_ctx.get_deep_index_window = lambda: ended(1)
        _hold(host_ctx.active_workspace)
        with _sent_to(_Host(host)):
            block = _block(await section_result(app))
        assert block["route"] == "own"
        assert block["deep_index_ended_early"] == {"reread": 1, "of": 2}

    async def test_the_host_returns_every_list_whole_and_no_join(self, root):
        app, _ctx, host, host_ctx = await _two_apps(root)
        _hold(host_ctx.active_workspace)
        answer = _Host(host)
        with _sent_to(answer):
            data = await section_result(app, max_items=1)
        (reply,) = answer.replies
        half = reply.structuredContent["model_half"]
        notify = {r["id"]: r for r in half["requirements"]}[NOTIFY]
        assert len(notify["assertions"]) == notify["assertions_total"] == 6
        assert len(notify["tests"]) == 10
        assert "readback" not in notify
        assert "link_state" not in notify
        assert len(half["unlisted"]) == 6
        assert "text" not in reply.structuredContent
        assert "normative_statements" not in reply.structuredContent
        # The cut is this process's.
        notify_here = {r["id"]: r for r in _block(data)["requirements"]}[NOTIFY]
        assert len(notify_here["assertions"]) == 1
        assert notify_here["assertions_total"] == 6
        assert notify_here["link_state"] == "linked"

    async def test_a_statement_links_a_requirement_by_its_full_manifest_text(
        self, root
    ):
        # subcode's text becomes its statement after 130 characters: only its full
        # text contains the statement; the first 120 characters a row carries do
        # not, and the statement does not contain them.
        app, _ctx, host, host_ctx = await _two_apps(root)
        statement = (await section_result(app))["normative_statements"][1]["text"]
        assert SUBCODE_TEXT in statement
        preamble = "On the UPDATE path, " + "the speaker reads each attribute. " * 4
        assert len(preamble) > 120
        manifest = section_manifest().replace(
            f'text: "{SUBCODE_TEXT}"', f'text: "{preamble}{statement}"'
        )
        (root / BGP / "rfc4271_requirements.yaml").write_text(manifest)
        _hold(host_ctx.active_workspace)
        with _sent_to(_Host(host)):
            data = await section_result(app)
        assert _block(data)["route"] == "own"
        assert [s["links"] for s in data["normative_statements"]][1] == [SUBCODE]

    async def test_the_read_back_is_read_from_this_processs_stored_index(
        self, root, monkeypatch, tmp_path
    ):
        """The stored index is found from the layout, with no copy loaded.

        A delegated call never loads the copy, so the read-back's index directory
        comes from the workspace layout.
        """
        app, ctx, host, host_ctx = await _two_apps(root)
        index = root / BGP / ".ivy-index"
        index.mkdir(exist_ok=True)
        (index / "manifest.json").write_text("{}")
        save_readbacks(
            str(index),
            {
                key: ReadbackRecord(
                    witness_hash=key,
                    rendering="r",
                    model="m",
                    created_at="2026-11-03T17:00:00",
                    req_ids=[named],
                )
                for key, named in (
                    (witness_hash("m ~= n", "require", event=_EVENT), NOTIFY),
                    (witness_hash("m = n", "require", event=_EVENT), RULES[0]),
                )
            },
        )
        # As after a start that deferred the stored-index load: no copy here.
        monkeypatch.setattr(ctx, "workspace_context", None)
        _hold(host_ctx.active_workspace)
        with _sent_to(_Host(host)):
            block = _block(await section_result(app))
        assert block["route"] == "own"
        records = {r["id"]: r for r in block["requirements"]}
        # update's line 10 has the words of the notify lines and subcode's tag.
        assert records[NOTIFY]["readback"] is records[SUBCODE]["readback"] is True
        assert records[RULES[1]]["readback"] is False
        # No line asserts what the read-back recorded for it describes.
        assert records[RULES[0]]["readback"] is False

    async def test_a_repeated_call_says_what_was_recorded_since(self, root):
        """No Ivy file moves with a read-back; an unmoved repeat is not run again."""
        app, _ctx = app_and_context(root, stored_section_graph(root))
        await set_workspace(app, group="bgp")
        index = root / BGP / ".ivy-index"
        index.mkdir(exist_ok=True)
        (index / "manifest.json").write_text("{}")

        await section_result(app)
        repeat = await section_result(app)
        key = witness_hash("m ~= n", "require", event=_EVENT)
        record = ReadbackRecord(key, "r", "m", "2026-11-03T17:00:00", [NOTIFY])
        save_readbacks(str(index), {key: record})
        after = await section_result(app)

        read_back = [
            {r["id"]: r["readback"] for r in _block(data)["requirements"]}[NOTIFY]
            for data in (repeat, after)
        ]
        assert read_back == [False, True]
        assert "recovered_from" in repeat and "recovered_from" not in after

    async def test_another_sessions_host_says_so(self, root):
        app, _ctx, host, host_ctx = await _two_apps(root)
        _hold(host_ctx.active_workspace, rule=sidecar_client.ROUTE_SLOT)
        sidecar_client.set_own_host_status((19999, "is not adopted yet"))
        with _sent_to(_Host(host)):
            data = await section_result(app)
        assert _block(data)["route"] == "slot"
        (warning,) = [
            w
            for w in data.get("warnings", [])
            if w.startswith(sidecar_client.SLOT_ANSWER_CODE)
        ]
        assert f"session {_HOST_SESSION}, port {_PORT}" in warning

    async def test_the_host_keeps_nothing_and_this_process_keeps_the_whole(
        self, root, monkeypatch
    ):
        app, _ctx, host, host_ctx = await _two_apps(root)
        _hold(host_ctx.active_workspace)
        as_a_client(monkeypatch)
        answer = _Host(host)
        with _sent_to(answer):
            text = await section_text(app, protocol="bgp", max_items=1)
        (call,) = answer.calls
        assert "protocol" not in call.kwargs
        assert len(list(preserved_store(root).iterdir())) == 1
        kept = kept_result(root, header_of(text)["preserved_output"])
        block = kept["model_information"]
        assert block["route"] == "own"
        notify = {r["id"]: r for r in block["requirements"]}[NOTIFY]
        assert len(notify["assertions"]) == 6

    async def test_the_wait_ends_inside_the_calls_budget_and_the_host_first(self, root):
        app, _ctx, host, host_ctx = await _two_apps(root)
        _hold(host_ctx.active_workspace)
        answer = _Host(host)
        with _sent_to(answer):
            await section_result(app)
        (call,) = answer.calls
        cfg = get_config()
        budget = cfg.effective_tool_timeout("ivy_rfc")
        assert call.deadline + cfg.sidecar_handshake_timeout < budget
        assert 0 < call.meta[_MARKER]["deadline_s"] < call.deadline

    async def test_the_sub_call_is_recorded_as_a_delegation(self, root, tmp_path):
        app, _ctx, host, host_ctx = await _two_apps(root)
        _hold(host_ctx.active_workspace)
        with _sent_to(_Host(host)):
            await section_result(app)
        rows = [
            r
            for r in _rows(tmp_path)
            if r["event_type"] in ("delegation_start", "delegation_end")
        ]
        assert [(r["event_type"], r["name"]) for r in rows] == [
            ("delegation_start", "ivy_rfc"),
            ("delegation_end", "ivy_rfc"),
        ]
        end = rows[1]
        assert end["status"] == "returned"
        assert end["payload"]["route"] == "own"
        assert end["payload"]["port"] == _PORT


# ---------------------------------------------------------------------------
# The host on its own: the deadline, the marker
# ---------------------------------------------------------------------------


class TestTheHostItself:
    async def test_the_host_answers_late_before_its_reading_ends(self, root):
        host, host_ctx = app_and_context(root, stored_section_graph(root))
        await set_workspace(host, group="bgp")
        real = rfc_tools.read_scope

        async def slow(*args, **kwargs):
            await asyncio.sleep(1.0)
            return await real(*args, **kwargs)

        meta = {
            _MARKER: {
                "selection": {
                    "active_group": "bgp",
                    "active_layers": sorted(host_ctx.active_workspace.active_layers),
                    "active_tests": [],
                    "granularity": "protocol",
                    "set_by": "explicit",
                },
                "deadline_s": 0.1,
            }
        }
        fn = host._tool_manager.get_tool("ivy_rfc").fn
        started = time.monotonic()
        with (
            rfc_4271_fetched(),
            patch.object(rfc_tools, "read_scope", side_effect=slow),
        ):
            reply = await asyncio.create_task(
                fn(
                    mode="section",
                    number="4271",
                    section="6.3",
                    mcp_ctx=_over_http(meta),
                )
            )
        assert time.monotonic() - started < 0.8
        data = _as_sent(reply).structuredContent
        assert data["model_half_late"] == {"seconds": 0.1}
        assert "model_half" not in data

    async def test_a_marker_over_stdio_asks_for_nothing(self, root):
        host, host_ctx = app_and_context(root, stored_section_graph(root))
        await set_workspace(host, group="bgp")
        meta = {
            _MARKER: {
                "selection": {
                    "active_group": "bgp",
                    "active_layers": sorted(host_ctx.active_workspace.active_layers),
                    "active_tests": [],
                    "granularity": "protocol",
                    "set_by": "explicit",
                },
                "deadline_s": 5.0,
            }
        }
        stdio = SimpleNamespace(
            request_context=SimpleNamespace(
                meta=RequestParams.Meta.model_validate(meta), request=None
            ),
            report_progress=AsyncMock(),
        )
        fn = host._tool_manager.get_tool("ivy_rfc").fn
        with rfc_4271_fetched():
            reply = await asyncio.create_task(
                fn(mode="section", number="4271", section="6.3", mcp_ctx=stdio)
            )
        data = _as_sent(reply).structuredContent
        assert "model_half" not in data
        assert data["text"]

    async def test_a_call_without_the_marker_is_an_ordinary_section_call(self, root):
        host, _host_ctx = app_and_context(root, stored_section_graph(root))
        await set_workspace(host, group="bgp")
        fn = host._tool_manager.get_tool("ivy_rfc").fn
        with rfc_4271_fetched():
            reply = await asyncio.create_task(
                fn(mode="section", number="4271", section="6.3", mcp_ctx=_over_http({}))
            )
        data = _as_sent(reply).structuredContent
        assert "model_half" not in data
        assert data["text"]
        assert "model_information" in data


# ---------------------------------------------------------------------------
# Not sent: read here, and say why
# ---------------------------------------------------------------------------


class TestNotSent:
    async def test_no_language_server_on_the_route(self, root):
        app, _ctx, _host, _host_ctx = await _two_apps(root)
        with _sent_to(AsyncMock()) as send:
            block = _block(await section_result(app))
        send.assert_not_called()
        assert block["route"] == "local"
        assert block["reason"] == NO_SIDECAR
        assert block["graph"] == "stored_indexes"

    async def test_a_host_that_states_no_selection(self, root, tmp_path):
        app, _ctx, _host, _host_ctx = await _two_apps(root)
        _hold(None)
        with _sent_to(AsyncMock()) as send:
            block = _block(await section_result(app))
        send.assert_not_called()
        assert (block["route"], block["reason"]) == ("local", NO_SELECTION)
        end = [r for r in _rows(tmp_path) if r["event_type"] == "delegation_end"]
        assert [r["status"] for r in end] == ["not_sent"]

    async def test_a_host_holding_another_selection(self, root):
        app, _ctx, _host, _host_ctx = await _two_apps(root)
        _hold(
            ActiveWorkspace(
                active_group="quic",
                active_layers={"quic"},
                active_tests=[],
                granularity="protocol",
                set_by="explicit",
            )
        )
        with _sent_to(AsyncMock()) as send:
            block = _block(await section_result(app))
        send.assert_not_called()
        assert (block["route"], block["reason"]) == ("local", OTHER_SELECTION)

    async def test_a_host_not_reached_before_the_send(self, root):
        app, _ctx, _host, host_ctx = await _two_apps(root)
        _hold(host_ctx.active_workspace)
        with _sent_to(AsyncMock(return_value=None)) as send:
            block = _block(await section_result(app))
        send.assert_called_once()
        assert (block["route"], block["reason"]) == ("local", NOT_REACHED)

    async def test_a_host_whose_engine_predates_the_model_half(self, root):
        app, _ctx, _host, host_ctx = await _two_apps(root)
        local = await section_result(app)
        _hold(host_ctx.active_workspace)
        _past_the_retention()
        # An older host answers the call as an ordinary section call.
        old = CallToolResult(
            content=[TextContent(type="text", text="old")],
            structuredContent={**local, "outcome": local["outcome"]},
        )
        with _sent_to(AsyncMock(return_value=old)):
            block = _block(await section_result(app))
        assert (block["route"], block["reason"]) == ("local", OLD_HOST)
        assert _without_where(block) == _without_where(_block(local))

    async def test_a_host_that_answers_an_error(self, root):
        app, _ctx, _host, host_ctx = await _two_apps(root)
        _hold(host_ctx.active_workspace)
        error = CallToolResult(
            content=[TextContent(type="text", text="boom")],
            structuredContent={
                "success": False,
                "message": "Internal error in ivy_rfc: boom",
                "outcome": {"tool": "ivy_rfc", "status": "ERROR", "reason": "x"},
            },
            isError=True,
        )
        with _sent_to(AsyncMock(return_value=error)):
            block = _block(await section_result(app))
        assert block["route"] == "local"
        assert block["reason"] == HOST_ERROR + "Internal error in ivy_rfc: boom"


# ---------------------------------------------------------------------------
# Not back in time, or lost: withheld, never read again here
# ---------------------------------------------------------------------------


class TestWithheld:
    async def _withheld(self, app, answer):
        calls = []
        real = rfc_tools.read_scope

        async def counted(*args, **kwargs):
            calls.append(args)
            return await real(*args, **kwargs)

        with (
            _sent_to(answer),
            patch.object(rfc_tools, "read_scope", side_effect=counted),
        ):
            data = await section_result(app)
        return data, calls

    def _assert_withheld(self, data):
        assert "model_information" not in data
        assert all(s["links"] is None for s in data["normative_statements"])
        assert data["text"]
        outcome = data["outcome"]
        assert outcome["status"] == _outcome.INCOMPLETE
        assert outcome["reason"] == "still_computing"
        assert outcome["partial"] is True

    async def test_a_host_that_answers_late(self, root):
        app, ctx, host, host_ctx = await _two_apps(root)
        _hold(host_ctx.active_workspace)
        real = rfc_tools.read_scope
        readers = []

        async def slow(*args, **kwargs):
            readers.append(kwargs["ctx"])
            await asyncio.sleep(1.0)
            return await real(*args, **kwargs)

        with (
            _sent_to(_Host(host, deadline=0.1)),
            patch.object(rfc_tools, "read_scope", side_effect=slow),
        ):
            data = await section_result(app)
        self._assert_withheld(data)
        head, tail = _late("this session's Language Server")
        (warning,) = [w for w in _stated(data) if w.startswith(head)]
        assert warning.endswith(tail)
        # Only the host ever reads; this process starts no reading of its own.
        assert all(reader is host_ctx for reader in readers)
        assert ctx is not host_ctx

    async def test_a_wait_that_runs_out_reads_as_late(self, root):
        app, _ctx, _host, host_ctx = await _two_apps(root)
        _hold(host_ctx.active_workspace, rule=sidecar_client.ROUTE_SLOT)
        out = sidecar_client.LostInFlight(
            tool="ivy_rfc", elapsed_s=18.0, cause="the deadline", timed_out=True
        )
        data, calls = await self._withheld(app, AsyncMock(return_value=out))
        self._assert_withheld(data)
        head, tail = _late("the workspace slot's host")
        assert any(w.startswith(head) and w.endswith(tail) for w in _stated(data))
        assert calls == []

    async def test_a_host_whose_own_call_gave_up_reads_as_late(self, root):
        app, _ctx, _host, host_ctx = await _two_apps(root)
        _hold(host_ctx.active_workspace)
        gave_up = CallToolResult(
            content=[TextContent(type="text", text="queued")],
            structuredContent={
                "success": False,
                "message": "Tool queued too long (>15s). Other tools may be stuck.",
                "outcome": {
                    "tool": "ivy_rfc",
                    "status": "INCOMPLETE",
                    "reason": "queue_timeout",
                },
            },
            isError=True,
        )
        data, calls = await self._withheld(app, AsyncMock(return_value=gave_up))
        self._assert_withheld(data)
        head, tail = _late("this session's Language Server")
        assert any(w.startswith(head) and w.endswith(tail) for w in _stated(data))
        assert calls == []

    async def test_a_lost_answer(self, root, tmp_path):
        app, _ctx, _host, host_ctx = await _two_apps(root)
        _hold(host_ctx.active_workspace)
        out = sidecar_client.LostInFlight(
            tool="ivy_rfc", elapsed_s=3.0, cause="ConnectError: gone"
        )
        data, calls = await self._withheld(app, AsyncMock(return_value=out))
        self._assert_withheld(data)
        assert _lost("this session's Language Server") in _stated(data)
        assert calls == []
        end = [r for r in _rows(tmp_path) if r["event_type"] == "delegation_end"]
        assert [r["status"] for r in end] == ["lost"]

    @pytest.mark.parametrize(
        "rule, server",
        [
            (sidecar_client.ROUTE_OWN, "this session's Language Server"),
            (sidecar_client.ROUTE_SLOT, "the workspace slot's host"),
        ],
    )
    async def test_a_host_that_ended_and_the_same_call_again(self, root, rule, server):
        app, _ctx, _host, host_ctx = await _two_apps(root)
        _hold(host_ctx.active_workspace, rule=rule)
        out = sidecar_client.LostInFlight(
            tool="ivy_rfc", elapsed_s=3.0, cause="ConnectError: gone", host_ended=True
        )
        # Nothing serves the held port when the call is made again.
        answers = AsyncMock(side_effect=[out, None])
        data, calls = await self._withheld(app, answers)
        self._assert_withheld(data)
        assert _ended(server) in _stated(data)
        assert calls == []

        again, calls = await self._withheld(app, answers)
        assert _block(again)["route"] == "local"
        assert len(calls) == 1


# ---------------------------------------------------------------------------
# What a client reads: the reading line names where it was read
# ---------------------------------------------------------------------------


class TestTheReadingLine:
    async def test_a_delegated_block_names_the_server(self, root, monkeypatch):
        app, _ctx, host, host_ctx = await _two_apps(root)
        _hold(host_ctx.active_workspace)
        as_a_client(monkeypatch)
        with _sent_to(_Host(host)):
            line = body_of(await section_text(app)).split("\n")[2]
        assert "; graph language_server; " in line
        assert line.endswith("; read on this session's Language Server.")

    async def test_a_slot_block_names_the_slots_host(self, root, monkeypatch):
        app, _ctx, host, host_ctx = await _two_apps(root)
        _hold(host_ctx.active_workspace, rule=sidecar_client.ROUTE_SLOT)
        as_a_client(monkeypatch)
        with _sent_to(_Host(host)):
            line = body_of(await section_text(app)).split("\n")[2]
        assert line.endswith("; read on the workspace slot's host.")

    async def test_a_local_block_names_the_mcp_process_and_why(self, root, monkeypatch):
        app, _ctx, _host, _host_ctx = await _two_apps(root)
        as_a_client(monkeypatch)
        line = body_of(await section_text(app)).split("\n")[2]
        assert line.endswith(f"; read in the MCP process: {NO_SIDECAR}.")


async def test_the_description_names_the_server_and_its_late_answer(root):
    from ivy_lsp.mcp.tools import DESCRIPTION_BUDGET

    app, _ctx = app_and_context(root)
    (tool,) = [t for t in await app.list_tools() if t.name == "ivy_rfc"]
    description = tool.description
    assert len(description) <= DESCRIPTION_BUDGET
    assert "read as one ivy_coverage call reads, on the server it reaches:" in (
        description
    )
    assert (
        "While the workspace's files are still analysed, or that server does not "
        "answer in time, it answers INCOMPLETE with the RFC half whole."
    ) in description


def test_the_rfc_constant_is_the_trees():
    # The imported tree's names, so a change there shows here.
    assert RFC == "rfc4271"
    assert NOTIFY.startswith(RFC)
