"""One diagnostic channel per client: a client that pulls is pushed nothing.

A client whose handshake declares pull support (``textDocument.diagnostic``)
reads its diagnostics by request, so a push would show each one twice; a
client that declares none (Claude Code) takes pushes. The publish wrapper
installed by the server withholds every push from a pulling client and counts
only the pushes it delivers.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import re
from pathlib import Path

import pytest
from lsprotocol import types as lsp

from ivy_lsp.core.diagnostics import get_active_mode
from ivy_lsp.lsp.diagnostics.compute import compute_diagnostics
from ivy_lsp.lsp.server import IvyLanguageServer
from tests.helpers.mcp_helpers import extract_text, get_mcp_app

_URI = "file:///workspace/spec.ivy"
_PUBLISH = "textDocument/publishDiagnostics"


def _pull_capabilities() -> lsp.ClientCapabilities:
    return lsp.ClientCapabilities(
        text_document=lsp.TextDocumentClientCapabilities(
            diagnostic=lsp.DiagnosticClientCapabilities()
        )
    )


def _server_sending_to(sent: list) -> IvyLanguageServer:
    """A server whose outgoing notifications land in *sent*."""
    server = IvyLanguageServer()

    def _record(method, params=None):
        sent.append((method, params))

    # The wrapper's original publish is pygls's bound method, which looks up
    # protocol.notify at each call, so replacing it here catches every send.
    server.protocol.notify = _record  # type: ignore[method-assign]
    return server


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
            )
        ],
    )


class TestPushGate:
    def test_a_client_that_pulls_is_sent_no_push_and_none_is_counted(self):
        sent: list = []
        server = _server_sending_to(sent)
        server.protocol.client_capabilities = _pull_capabilities()
        before = server.audit_summary()["diagnostics_published"]

        server.text_document_publish_diagnostics(_params())

        assert [m for m, _ in sent if m == _PUBLISH] == []
        assert server.audit_summary()["diagnostics_published"] == before

    def test_a_client_that_declares_no_pull_is_sent_the_push_and_it_is_counted(
        self,
    ):
        sent: list = []
        server = _server_sending_to(sent)
        server.protocol.client_capabilities = lsp.ClientCapabilities()
        before = server.audit_summary()["diagnostics_published"]
        params = _params()

        server.text_document_publish_diagnostics(params)

        assert sent == [(_PUBLISH, params)]
        assert server.audit_summary()["diagnostics_published"] == before + 1

    def test_a_server_never_initialised_pushes(self):
        sent: list = []
        server = _server_sending_to(sent)
        params = _params()

        server.text_document_publish_diagnostics(params)

        assert sent == [(_PUBLISH, params)]
        assert server.audit_summary()["diagnostics_published"] == 1

    def test_a_withheld_push_writes_a_debug_record_naming_the_uri(self, caplog):
        sent: list = []
        server = _server_sending_to(sent)
        server.protocol.client_capabilities = _pull_capabilities()
        caplog.set_level(logging.DEBUG, logger="ivy_lsp.lsp.server")

        server.text_document_publish_diagnostics(_params())

        withheld = [
            r
            for r in caplog.records
            if r.name == "ivy_lsp.lsp.server"
            and r.levelno == logging.DEBUG
            and "withheld" in r.getMessage()
        ]
        assert len(withheld) == 1
        assert _URI in withheld[0].getMessage()
        assert "pulls" in withheld[0].getMessage()


def _diagnostic(severity: lsp.DiagnosticSeverity | None) -> lsp.Diagnostic:
    return lsp.Diagnostic(
        range=lsp.Range(lsp.Position(0, 0), lsp.Position(0, 1)),
        message=severity.name if severity else "none",
        severity=severity,
    )


def _one_of_each() -> list[lsp.Diagnostic]:
    """One diagnostic of each severity, and one that names none."""
    return [_diagnostic(severity) for severity in (*lsp.DiagnosticSeverity, None)]


class TestThePushFollowsTheDiagnosticMode:
    """A push holds what the ``diagnostic_mode`` setting shows, and is counted so."""

    @pytest.mark.parametrize(
        ("mode", "sent_messages"),
        [
            (None, ["Error", "Warning", "Information", "Hint", "none"]),
            ("strict", ["Error", "Warning", "Information", "Hint", "none"]),
            ("standard", ["Error", "Warning", "Information", "none"]),
            ("basic", ["Error", "none"]),
        ],
    )
    def test_a_push_holds_the_severities_the_mode_shows(
        self, monkeypatch, caplog, mode, sent_messages
    ):
        monkeypatch.delenv("IVY_LSP_DIAGNOSTIC_MODE", raising=False)
        if mode is not None:
            monkeypatch.setenv("IVY_LSP_DIAGNOSTIC_MODE", mode)
        sent: list = []
        server = _server_sending_to(sent)
        caplog.set_level(logging.DEBUG, logger="ivy_lsp.lsp.server")
        given = _one_of_each()

        server.text_document_publish_diagnostics(
            lsp.PublishDiagnosticsParams(uri=_URI, version=7, diagnostics=given)
        )

        [(_method, params)] = sent
        assert (params.uri, params.version) == (_URI, 7)
        assert [d.message for d in params.diagnostics] == sent_messages
        # The caller's list, which may be the cache's own, keeps every one.
        assert given == _one_of_each()
        assert any(
            f"count={len(sent_messages)}" in r.getMessage() for r in caplog.records
        )

    def test_a_push_the_mode_empties_is_sent_to_clear_the_last_one(self, monkeypatch):
        monkeypatch.setenv("IVY_LSP_DIAGNOSTIC_MODE", "basic")
        sent: list = []
        server = _server_sending_to(sent)

        server.text_document_publish_diagnostics(
            lsp.PublishDiagnosticsParams(
                uri=_URI, diagnostics=[_diagnostic(lsp.DiagnosticSeverity.Hint)]
            )
        )

        [(_method, params)] = sent
        assert params.diagnostics == []
        assert server.audit_summary()["diagnostics_published"] == 1

    def test_a_mistyped_mode_sends_everything_and_warns_once(self, monkeypatch, caplog):
        monkeypatch.setenv("IVY_LSP_DIAGNOSTIC_MODE", "standrad")
        sent: list = []
        server = _server_sending_to(sent)

        for _ in range(3):
            server.text_document_publish_diagnostics(
                lsp.PublishDiagnosticsParams(uri=_URI, diagnostics=_one_of_each())
            )

        assert [len(params.diagnostics) for _method, params in sent] == [5, 5, 5]
        warned = [
            r.getMessage()
            for r in caplog.records
            if r.levelno == logging.WARNING and "standrad" in r.getMessage()
        ]
        assert len(warned) == 1, warned


@pytest.mark.asyncio
async def test_a_mode_hides_nothing_from_the_tool_or_the_computed_list(
    monkeypatch, tmp_path
):
    """``ivy_diagnostics`` can list a problem that the editor is not shown."""
    monkeypatch.setenv("IVY_LSP_DIAGNOSTIC_MODE", "basic")
    source = "#lang ivy1.7\naction a = {\n    # require x > 0\n    y := 1\n}\n"
    (tmp_path / "a.ivy").write_text(source, encoding="utf-8")
    hidden = "ivy.require.commentedOut"

    computed = compute_diagnostics(None, source, str(tmp_path / "a.ivy"), None, None)
    answer = await get_mcp_app(str(tmp_path)).call_tool(
        "ivy_diagnostics", {"relative_path": "a.ivy", "mode": "structural"}
    )

    assert hidden in {d.code for d in computed}
    assert hidden not in {d.code for d in get_active_mode().shown(computed)}
    assert hidden in extract_text(answer)


@pytest.mark.parametrize(
    ("capabilities", "pull", "refresh"),
    [
        pytest.param(None, False, False, id="no-capabilities"),
        pytest.param(lsp.ClientCapabilities(), False, False, id="empty-handshake"),
        pytest.param(
            lsp.ClientCapabilities(text_document=lsp.TextDocumentClientCapabilities()),
            False,
            False,
            id="text-document-without-diagnostic",
        ),
        pytest.param(_pull_capabilities(), True, False, id="diagnostic-declared"),
        pytest.param(
            lsp.ClientCapabilities(
                workspace=lsp.WorkspaceClientCapabilities(
                    diagnostics=lsp.DiagnosticWorkspaceClientCapabilities(
                        refresh_support=True
                    )
                )
            ),
            False,
            True,
            id="refresh-support-true",
        ),
        pytest.param(
            lsp.ClientCapabilities(
                workspace=lsp.WorkspaceClientCapabilities(
                    diagnostics=lsp.DiagnosticWorkspaceClientCapabilities(
                        refresh_support=False
                    )
                )
            ),
            False,
            False,
            id="refresh-support-false",
        ),
        pytest.param(
            lsp.ClientCapabilities(
                workspace=lsp.WorkspaceClientCapabilities(
                    diagnostics=lsp.DiagnosticWorkspaceClientCapabilities(
                        refresh_support=None
                    )
                )
            ),
            False,
            False,
            id="refresh-support-none",
        ),
        pytest.param(
            lsp.ClientCapabilities(workspace=lsp.WorkspaceClientCapabilities()),
            False,
            False,
            id="workspace-without-diagnostics",
        ),
    ],
)
def test_capability_reads(capabilities, pull, refresh):
    server = IvyLanguageServer()
    server.protocol.client_capabilities = capabilities

    assert server.pull_client is pull
    assert server.refresh_client is refresh


def test_a_server_never_initialised_reads_as_a_push_client_without_refresh():
    server = IvyLanguageServer()

    assert server.pull_client is False
    assert server.refresh_client is False


def test_the_audit_summary_names_delivered_pushes_and_pulls_only():
    summary = IvyLanguageServer().audit_summary()

    assert set(summary) == {
        "request_counts",
        "diagnostics_published",
        "diagnostic_pull_requests",
    }
    assert summary["request_counts"] == {}
    assert summary["diagnostics_published"] == 0
    assert summary["diagnostic_pull_requests"] == 0


_REFRESH = "workspace/diagnostic/refresh"


def _refresh_capabilities() -> lsp.ClientCapabilities:
    return lsp.ClientCapabilities(
        text_document=lsp.TextDocumentClientCapabilities(
            diagnostic=lsp.DiagnosticClientCapabilities()
        ),
        workspace=lsp.WorkspaceClientCapabilities(
            diagnostics=lsp.DiagnosticWorkspaceClientCapabilities(refresh_support=True)
        ),
    )


def _server_requesting_to(requests: list) -> IvyLanguageServer:
    """A server whose outgoing requests land in *requests* with their futures.

    Each request is answered by a ``concurrent.futures.Future`` kept beside it,
    as pygls answers one, for the test to complete.
    """
    server = IvyLanguageServer()

    def _record(method, params=None, callback=None, msg_id=None):
        future: concurrent.futures.Future = concurrent.futures.Future()
        requests.append((method, params, future))
        return future

    # pygls's request methods look up protocol.send_request at each call.
    server.protocol.send_request = _record  # type: ignore[method-assign]
    return server


def _refreshes(requests: list) -> list:
    return [future for method, _params, future in requests if method == _REFRESH]


class TestAskForNewPull:
    """A client that pulls is asked to pull again, once per turn of the loop."""

    @pytest.mark.asyncio
    async def test_a_refresh_client_is_sent_one_refresh_per_ask(self):
        requests: list = []
        server = _server_requesting_to(requests)
        server.protocol.client_capabilities = _refresh_capabilities()

        server.ask_for_new_pull()
        await asyncio.sleep(0)

        assert [(m, p) for m, p, _f in requests] == [(_REFRESH, None)]

    @pytest.mark.asyncio
    async def test_asks_in_one_loop_turn_send_one_refresh(self):
        requests: list = []
        server = _server_requesting_to(requests)
        server.protocol.client_capabilities = _refresh_capabilities()

        server.ask_for_new_pull()
        server.ask_for_new_pull()
        server.ask_for_new_pull()
        await asyncio.sleep(0)

        assert len(_refreshes(requests)) == 1

    @pytest.mark.asyncio
    async def test_an_ask_after_the_send_sends_again(self):
        requests: list = []
        server = _server_requesting_to(requests)
        server.protocol.client_capabilities = _refresh_capabilities()

        server.ask_for_new_pull()
        await asyncio.sleep(0)
        server.ask_for_new_pull()
        await asyncio.sleep(0)

        assert len(_refreshes(requests)) == 2

    @pytest.mark.asyncio
    async def test_a_client_without_refresh_support_is_sent_none(self):
        requests: list = []
        server = _server_requesting_to(requests)
        server.protocol.client_capabilities = _pull_capabilities()

        server.ask_for_new_pull()
        await asyncio.sleep(0)

        assert requests == []

    @pytest.mark.asyncio
    async def test_a_server_never_initialised_sends_none(self):
        requests: list = []
        server = _server_requesting_to(requests)

        server.ask_for_new_pull()
        await asyncio.sleep(0)

        assert requests == []

    @pytest.mark.asyncio
    async def test_a_client_declaring_neither_pull_nor_refresh_is_sent_none(self):
        requests: list = []
        server = _server_requesting_to(requests)
        server.protocol.client_capabilities = lsp.ClientCapabilities()

        server.ask_for_new_pull()
        await asyncio.sleep(0)

        assert requests == []

    @pytest.mark.asyncio
    async def test_a_refused_refresh_logs_one_warning(self, caplog):
        requests: list = []
        server = _server_requesting_to(requests)
        server.protocol.client_capabilities = _refresh_capabilities()
        server.ask_for_new_pull()
        await asyncio.sleep(0)
        [future] = _refreshes(requests)

        with caplog.at_level(logging.WARNING, logger="ivy_lsp.lsp.server"):
            future.set_exception(RuntimeError("-32601 Unhandled method"))

        refused = [r for r in caplog.records if _REFRESH in r.getMessage()]
        assert [r.levelno for r in refused] == [logging.WARNING]
        assert "-32601" in refused[0].getMessage()

    @pytest.mark.asyncio
    async def test_a_cancelled_refresh_logs_nothing(self, caplog):
        requests: list = []
        server = _server_requesting_to(requests)
        server.protocol.client_capabilities = _refresh_capabilities()
        server.ask_for_new_pull()
        await asyncio.sleep(0)
        [future] = _refreshes(requests)

        with caplog.at_level(logging.DEBUG, logger="ivy_lsp.lsp.server"):
            future.cancel()

        assert [r for r in caplog.records if _REFRESH in r.getMessage()] == []

    @pytest.mark.asyncio
    async def test_a_send_that_raises_logs_a_warning_and_a_later_ask_sends(
        self, caplog
    ):
        requests: list = []
        server = _server_requesting_to(requests)
        server.protocol.client_capabilities = _refresh_capabilities()
        recording = server.protocol.send_request

        def _broken(*args, **kwargs):
            raise OSError("the stream is closed")

        server.protocol.send_request = _broken  # type: ignore[method-assign]
        with caplog.at_level(logging.WARNING, logger="ivy_lsp.lsp.server"):
            server.ask_for_new_pull()
            await asyncio.sleep(0)
        server.protocol.send_request = recording  # type: ignore[method-assign]
        server.ask_for_new_pull()
        await asyncio.sleep(0)

        failed = [r for r in caplog.records if _REFRESH in r.getMessage()]
        assert [r.levelno for r in failed] == [logging.WARNING]
        assert len(_refreshes(requests)) == 1

    def test_an_ask_off_the_event_loop_sends_none_and_logs_a_warning(self, caplog):
        requests: list = []
        server = _server_requesting_to(requests)
        server.protocol.client_capabilities = _refresh_capabilities()

        with caplog.at_level(logging.WARNING, logger="ivy_lsp.lsp.server"):
            server.ask_for_new_pull()

        assert requests == []
        off_loop = [r for r in caplog.records if _REFRESH in r.getMessage()]
        assert [r.levelno for r in off_loop] == [logging.WARNING]


@pytest.mark.parametrize(
    ("capabilities", "channel", "refresh"),
    [
        pytest.param(
            lsp.ClientCapabilities(),
            "by push",
            "it does not take refresh requests",
            id="neither",
        ),
        pytest.param(
            _pull_capabilities(),
            "by pull",
            "it does not take refresh requests",
            id="pull-only",
        ),
        pytest.param(
            lsp.ClientCapabilities(
                workspace=lsp.WorkspaceClientCapabilities(
                    diagnostics=lsp.DiagnosticWorkspaceClientCapabilities(
                        refresh_support=True
                    )
                )
            ),
            "by push",
            "it takes refresh requests",
            id="refresh-only",
        ),
        pytest.param(
            _refresh_capabilities(),
            "by pull",
            "it takes refresh requests",
            id="pull-and-refresh",
        ),
    ],
)
def test_one_info_record_names_the_clients_diagnostics_channel(
    capabilities, channel, refresh, caplog
):
    server = IvyLanguageServer()
    server.protocol.client_capabilities = capabilities

    with caplog.at_level(logging.INFO, logger="ivy_lsp.lsp.server"):
        server.log_diagnostics_channel()

    named = [
        r
        for r in caplog.records
        if r.name == "ivy_lsp.lsp.server" and "this client" in r.getMessage()
    ]
    assert [r.levelno for r in named] == [logging.INFO]
    assert channel in named[0].getMessage()
    assert refresh in named[0].getMessage()


_PACKAGE = Path(__file__).resolve().parent.parent / "ivy_lsp"
_GATE_MODULE = _PACKAGE / "lsp" / "server.py"
_DIRECT_SEND = re.compile(
    r"""["']textDocument/publishDiagnostics["']|TEXT_DOCUMENT_PUBLISH_DIAGNOSTICS"""
)


def test_no_module_but_the_server_names_the_push_method():
    """Every push goes through the gated ``text_document_publish_diagnostics``."""
    offenders = [
        f"{path.relative_to(_PACKAGE.parent)}:{number}"
        for path in sorted(_PACKAGE.rglob("*.py"))
        if path != _GATE_MODULE
        for number, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        )
        if _DIRECT_SEND.search(line)
    ]

    assert offenders == []
