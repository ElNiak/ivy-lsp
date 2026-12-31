"""A Language Server request is recorded from its dispatch to its answer.

Every request writes a ``request_start`` row at dispatch and a ``request_end`` row
when its response is sent, whatever kind of handler answers it, with the status the
answer carries and the waits its work met; a notification names its document; a push
delivered to the client writes a ``publish`` row timed from the document's latest open,
change or save.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from typing import Any

import pytest
from lsprotocol import types as lsp

from ivy_lsp.core.parsing.parser_session import ParserSession
from ivy_lsp.infra.observability import reset_session_logger, reset_session_pin
from ivy_lsp.infra.observability.core import get_call_id
from ivy_lsp.lsp.server import IvyLanguageServer
from tests.helpers.session_rows import enable_session_rows, read_rows, rows_of

_URI = "file:///workspace/spec.ivy"
_HELD_S = 0.3


@pytest.fixture(autouse=True)
def _fresh_session_logger():
    yield
    reset_session_logger()
    reset_session_pin()


class _Wire:
    """The client's end of the pipe: every message the server sends, decoded."""

    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []

    def write(self, data: bytes) -> None:
        self.sent.append(json.loads(data))

    def close(self) -> None:
        pass

    def answer_to(self, msg_id: int) -> dict[str, Any] | None:
        for message in self.sent:
            if message.get("id") == msg_id and "method" not in message:
                return message
        return None


def _server(wire: _Wire) -> IvyLanguageServer:
    server = IvyLanguageServer()
    server.protocol.set_writer(wire, include_headers=False)
    return server


def _receive(server: IvyLanguageServer, message: dict[str, Any]) -> None:
    protocol = server.protocol
    protocol.handle_message(protocol.structure_message({"jsonrpc": "2.0", **message}))


async def _answered(wire: _Wire, msg_id: int) -> dict[str, Any]:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        answer = wire.answer_to(msg_id)
        if answer is not None:
            return answer
        await asyncio.sleep(0.01)
    raise AssertionError(f"no answer to request {msg_id}")


async def _end_row(events: Any, method: str) -> dict[str, Any]:
    """Wait for a request's end row: a threaded handler's answer is sent before it."""
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        ends = rows_of(read_rows(events), "request_end", method)
        if ends:
            (end,) = ends
            return end
        await asyncio.sleep(0.01)
    raise AssertionError(f"no request_end row for {method}")


def _hold_parser_lock_for(seconds: float) -> threading.Thread:
    held = threading.Event()

    def hold() -> None:
        with ParserSession(holder="test-holder"):
            held.set()
            time.sleep(seconds)

    thread = threading.Thread(target=hold)
    thread.start()
    held.wait(5)
    return thread


async def test_a_request_writes_a_start_row_at_dispatch_and_an_end_row_at_its_answer(
    monkeypatch, tmp_path
):
    events = enable_session_rows(monkeypatch, tmp_path)
    wire = _Wire()
    server = _server(wire)

    @server.feature("ivy/test/slow")
    async def slow(params: Any) -> str:
        await asyncio.sleep(0.2)
        return "done"

    _receive(server, {"id": 1, "method": "ivy/test/slow", "params": {}})
    at_dispatch = read_rows(events)
    await _answered(wire, 1)
    rows = read_rows(events)

    assert [
        r["status"] for r in rows_of(at_dispatch, "request_start", "ivy/test/slow")
    ] == ["started"]
    assert rows_of(at_dispatch, "request_end") == []
    (start,) = rows_of(rows, "request_start", "ivy/test/slow")
    (end,) = rows_of(rows, "request_end", "ivy/test/slow")
    assert end["status"] == "ok"
    assert end["call_id"] == start["call_id"]
    assert end["duration_ms"] >= 150


async def test_a_threaded_request_runs_under_its_call_id_and_ends_with_its_lock_wait(
    monkeypatch, tmp_path
):
    events = enable_session_rows(monkeypatch, tmp_path)
    wire = _Wire()
    server = _server(wire)

    @server.feature("ivy/test/threaded")
    @server.thread()
    def threaded(params: Any) -> str | None:
        with ParserSession(holder="test-request"):
            pass
        return get_call_id()

    holder = _hold_parser_lock_for(_HELD_S)
    _receive(server, {"id": 2, "method": "ivy/test/threaded", "params": {}})
    answer = await _answered(wire, 2)
    end = await _end_row(events, "ivy/test/threaded")
    holder.join(5)

    (start,) = rows_of(read_rows(events), "request_start", "ivy/test/threaded")
    assert answer["result"] == start["call_id"]
    assert end["status"] == "ok"
    assert end["payload"]["parser_lock_ms"] >= _HELD_S * 1000 * 0.5
    assert end["payload"]["executor_ms"] >= 0


async def test_after_initialize_a_requests_default_executor_job_runs_under_its_call_id(
    monkeypatch, tmp_path
):
    events = enable_session_rows(monkeypatch, tmp_path)
    wire = _Wire()
    server = _server(wire)

    @server.feature("ivy/test/offloaded")
    async def offloaded(params: Any) -> str | None:
        return await asyncio.get_running_loop().run_in_executor(None, get_call_id)

    _receive(
        server,
        {
            "id": 10,
            "method": "initialize",
            "params": {"capabilities": {}, "processId": None},
        },
    )
    await _answered(wire, 10)
    _receive(server, {"id": 11, "method": "ivy/test/offloaded", "params": {}})
    answer = await _answered(wire, 11)

    (start,) = rows_of(read_rows(events), "request_start", "ivy/test/offloaded")
    assert answer["result"] == start["call_id"]


async def test_a_request_whose_handler_raises_ends_with_status_error(
    monkeypatch, tmp_path
):
    events = enable_session_rows(monkeypatch, tmp_path)
    wire = _Wire()
    server = _server(wire)

    @server.feature("ivy/test/broken")
    async def broken(params: Any) -> None:
        raise ValueError("broken handler")

    _receive(server, {"id": 3, "method": "ivy/test/broken", "params": {}})
    await _answered(wire, 3)

    (end,) = rows_of(read_rows(events), "request_end", "ivy/test/broken")
    assert end["status"] == "error"


async def test_a_cancelled_request_ends_with_status_cancelled(monkeypatch, tmp_path):
    events = enable_session_rows(monkeypatch, tmp_path)
    wire = _Wire()
    server = _server(wire)
    never = asyncio.Event()

    @server.feature("ivy/test/forever")
    async def forever(params: Any) -> None:
        await never.wait()

    _receive(server, {"id": 4, "method": "ivy/test/forever", "params": {}})
    await asyncio.sleep(0.05)
    _receive(server, {"method": "$/cancelRequest", "params": {"id": 4}})
    await _answered(wire, 4)

    (end,) = rows_of(read_rows(events), "request_end", "ivy/test/forever")
    assert end["status"] == "cancelled"


async def test_a_request_no_handler_serves_names_its_document_and_ends_in_error(
    monkeypatch, tmp_path
):
    events = enable_session_rows(monkeypatch, tmp_path)
    wire = _Wire()
    server = _server(wire)

    _receive(
        server,
        {
            "id": 5,
            "method": "textDocument/moniker",
            "params": {
                "textDocument": {"uri": _URI},
                "position": {"line": 0, "character": 0},
            },
        },
    )
    await _answered(wire, 5)

    rows = read_rows(events)
    (start,) = rows_of(rows, "request_start", "textDocument/moniker")
    (end,) = rows_of(rows, "request_end", "textDocument/moniker")
    assert start["payload"]["uri"] == _URI
    assert end["payload"]["uri"] == _URI
    assert end["status"] == "error"
    assert rows_of(rows, "request") == []


async def test_a_notification_row_names_its_document(monkeypatch, tmp_path):
    events = enable_session_rows(monkeypatch, tmp_path)
    server = _server(_Wire())

    _receive(
        server,
        {"method": "textDocument/didSave", "params": {"textDocument": {"uri": _URI}}},
    )

    (row,) = rows_of(read_rows(events), "notification", "textDocument/didSave")
    assert row["payload"]["uri"] == _URI


def _params() -> lsp.PublishDiagnosticsParams:
    return lsp.PublishDiagnosticsParams(
        uri=_URI,
        diagnostics=[
            lsp.Diagnostic(
                range=lsp.Range(
                    start=lsp.Position(line=0, character=0),
                    end=lsp.Position(line=0, character=1),
                ),
                message="an error",
                severity=lsp.DiagnosticSeverity.Error,
            ),
            lsp.Diagnostic(
                range=lsp.Range(
                    start=lsp.Position(line=1, character=0),
                    end=lsp.Position(line=1, character=1),
                ),
                message="a warning",
                severity=lsp.DiagnosticSeverity.Warning,
            ),
        ],
    )


def test_a_delivered_push_writes_a_publish_row_timed_from_the_documents_latest_save(
    monkeypatch, tmp_path
):
    events = enable_session_rows(monkeypatch, tmp_path)
    server = _server(_Wire())

    _receive(
        server,
        {"method": "textDocument/didSave", "params": {"textDocument": {"uri": _URI}}},
    )
    time.sleep(0.1)
    server.text_document_publish_diagnostics(_params())

    (row,) = rows_of(read_rows(events), "publish")
    assert row["payload"] == {"uri": _URI, "diagnostics": 2, "errors": 1}
    assert row["duration_ms"] >= 80


def test_a_publish_row_counts_the_diagnostics_the_mode_sent(monkeypatch, tmp_path):
    monkeypatch.setenv("IVY_LSP_DIAGNOSTIC_MODE", "basic")
    events = enable_session_rows(monkeypatch, tmp_path)
    wire = _Wire()
    server = _server(wire)

    server.text_document_publish_diagnostics(_params())

    (row,) = rows_of(read_rows(events), "publish")
    assert row["payload"] == {"uri": _URI, "diagnostics": 1, "errors": 1}
    (push,) = (m for m in wire.sent if m["method"].endswith("publishDiagnostics"))
    assert [d["message"] for d in push["params"]["diagnostics"]] == ["an error"]


def test_a_push_withheld_from_a_client_that_pulls_writes_no_publish_row(
    monkeypatch, tmp_path
):
    events = enable_session_rows(monkeypatch, tmp_path)
    server = _server(_Wire())
    server.protocol.client_capabilities = lsp.ClientCapabilities(
        text_document=lsp.TextDocumentClientCapabilities(
            diagnostic=lsp.DiagnosticClientCapabilities()
        )
    )

    server.text_document_publish_diagnostics(_params())

    assert rows_of(read_rows(events), "publish") == []
