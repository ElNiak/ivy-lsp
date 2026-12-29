# tests/test_active_test_commands.py
"""Tests for ivy/setActiveTest and ivy/listTests commands."""

import asyncio
import signal
from unittest.mock import MagicMock, patch

import pytest
from lsprotocol import types as lsp

from ivy_lsp.core.analysis.requirement_graph import RequirementGraph
from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel, TestScope
from ivy_lsp.lsp.commands import register
from ivy_lsp.lsp.diagnostics.publisher import DiagnosticCache
from tests.helpers.entry_point import framed, replies_of, run_lsp_child
from tests.helpers.include_editor import IncludeEditor
from tests.helpers.lsp_commands import namedtuple_params as _make_namedtuple_params
from tests.helpers.lsp_helpers import model_with_an_orphaned_tag

# ---------------------------------------------------------------------------
# Helpers (small, self-contained; tests/helpers/lsp_commands.py has one like the first)
# ---------------------------------------------------------------------------


def _make_registered_handlers():
    """Register handlers on a mock server and return (server, handlers dict)."""
    server = MagicMock()
    server.diagnostic_cache = DiagnosticCache()
    return server, _make_registered_handlers_of(server)


def _make_registered_handlers_of(server):
    """Register handlers on *server* and return them by method."""
    registered = {}

    def fake_feature(method, _options=None):
        def decorator(fn):
            registered[method] = fn
            return fn

        return decorator

    server.feature = fake_feature
    register(server)
    return registered


def _call(fn, *args, **kwargs):
    """Call a handler synchronously, running coroutines to completion."""
    result = fn(*args, **kwargs)
    if asyncio.iscoroutine(result):
        return asyncio.run(result)
    return result


def _diagnostic(message: str) -> lsp.Diagnostic:
    return lsp.Diagnostic(
        range=lsp.Range(
            start=lsp.Position(line=0, character=0),
            end=lsp.Position(line=0, character=1),
        ),
        message=message,
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def scoped_server():
    """Server with ScopedRequirementModel containing two test scopes."""
    server, registered = _make_registered_handlers()

    model = ScopedRequirementModel()
    scope_client = TestScope(
        test_file="/workspace/quic_client_test.ivy",
        include_closure=frozenset(
            {
                "/workspace/quic_client_test.ivy",
                "/workspace/quic_stack.ivy",
                "/workspace/quic_types.ivy",
            }
        ),
        exported_actions=frozenset({"quic.send_packet", "quic.send_frame"}),
        imported_actions=frozenset({"tls.handshake"}),
        tester_role="client",
        kind="entry_point",
    )
    scope_server = TestScope(
        test_file="/workspace/quic_server_test.ivy",
        include_closure=frozenset(
            {
                "/workspace/quic_server_test.ivy",
                "/workspace/quic_stack.ivy",
            }
        ),
        exported_actions=frozenset({"quic.recv_packet"}),
        imported_actions=frozenset(),
        tester_role="server",
        kind="entry_point",
    )
    model.register_test_scope(scope_client)
    model.register_test_scope(scope_server)

    server.indexer.requirement_graph = model
    return server, registered, model


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------


class TestNewCommandsRegistered:
    def test_set_active_test_registered(self):
        _server, registered = _make_registered_handlers()
        assert "ivy/setActiveTest" in registered

    def test_list_tests_registered(self):
        _server, registered = _make_registered_handlers()
        assert "ivy/listTests" in registered

    def test_compile_test_not_registered(self):
        _server, registered = _make_registered_handlers()
        assert "ivy/compileTest" not in registered

    def test_existing_commands_still_registered(self):
        _server, registered = _make_registered_handlers()
        assert "ivy/verify" in registered
        assert "ivy/compile" in registered
        assert "ivy/showModel" in registered


# ---------------------------------------------------------------------------
# ivy/setActiveTest
# ---------------------------------------------------------------------------


class TestSetActiveTestHandler:
    def test_set_known_test(self, scoped_server):
        server, registered, model = scoped_server
        params = _make_namedtuple_params(
            {
                "testFile": "/workspace/quic_client_test.ivy",
            }
        )
        result = _call(registered["ivy/setActiveTest"], params)
        assert result["success"] is True
        assert result["activeTest"] == "/workspace/quic_client_test.ivy"
        assert model.get_active_scope() is not None
        assert model.get_active_scope().tester_role == "client"

    def test_a_test_is_set_by_its_path_below_a_link(self, tmp_path):
        folder, link = tmp_path.resolve() / "there", tmp_path.resolve() / "link"
        folder.mkdir()
        link.symlink_to(folder)
        test = folder / "test.ivy"
        test.write_text("#lang ivy1.7\naction go\nexport go\n")
        params = _make_namedtuple_params({"testFile": str(link / "test.ivy")})
        with IncludeEditor(link) as editor:
            registered = _make_registered_handlers_of(editor.server)
            result = _call(registered["ivy/setActiveTest"], params)
        assert result == {"success": True, "activeTest": str(test)}

    def test_clear_active_test(self, scoped_server):
        server, registered, model = scoped_server
        # First set one
        model.set_active_test("/workspace/quic_client_test.ivy")
        # Then clear
        params = _make_namedtuple_params({"testFile": None})
        result = _call(registered["ivy/setActiveTest"], params)
        assert result["success"] is True
        assert result["activeTest"] is None
        assert model.get_active_scope() is None

    def test_set_unknown_test_returns_error(self, scoped_server):
        server, registered, model = scoped_server
        params = _make_namedtuple_params(
            {
                "testFile": "/workspace/nonexistent.ivy",
            }
        )
        result = _call(registered["ivy/setActiveTest"], params)
        assert result["success"] is False
        assert "error" in result

    def test_an_empty_test_file_is_refused_and_called_empty(self, scoped_server):
        _server, registered, model = scoped_server
        model.set_active_test("/workspace/quic_client_test.ivy")
        params = _make_namedtuple_params({"testFile": ""})
        result = _call(registered["ivy/setActiveTest"], params)
        assert result == {
            "success": False,
            "error": "testFile is empty; null chooses no test",
            "activeTest": "/workspace/quic_client_test.ivy",
        }

    def test_no_scoped_model_returns_error(self):
        server, registered = _make_registered_handlers()
        # Plain RequirementGraph, not ScopedRequirementModel
        server.indexer.requirement_graph = RequirementGraph()
        params = _make_namedtuple_params(
            {
                "testFile": "/workspace/test.ivy",
            }
        )
        result = _call(registered["ivy/setActiveTest"], params)
        assert result["success"] is False
        assert "error" in result

    def test_switch_between_tests(self, scoped_server):
        server, registered, model = scoped_server
        params_a = _make_namedtuple_params(
            {
                "testFile": "/workspace/quic_client_test.ivy",
            }
        )
        params_b = _make_namedtuple_params(
            {
                "testFile": "/workspace/quic_server_test.ivy",
            }
        )
        _call(registered["ivy/setActiveTest"], params_a)
        assert model.get_active_scope().tester_role == "client"
        _call(registered["ivy/setActiveTest"], params_b)
        assert model.get_active_scope().tester_role == "server"

    def test_set_unknown_after_known_returns_error(self, scoped_server):
        """Setting unknown test after known one must fail, not silently keep the old."""
        server, registered, model = scoped_server
        params_valid = _make_namedtuple_params(
            {
                "testFile": "/workspace/quic_client_test.ivy",
            }
        )
        result = _call(registered["ivy/setActiveTest"], params_valid)
        assert result["success"] is True

        params_unknown = _make_namedtuple_params(
            {
                "testFile": "/workspace/nonexistent.ivy",
            }
        )
        result = _call(registered["ivy/setActiveTest"], params_unknown)
        assert result["success"] is False
        assert "error" in result


# ---------------------------------------------------------------------------
# ivy/listTests
# ---------------------------------------------------------------------------


class TestListTestsHandler:
    def test_list_with_scopes(self, scoped_server):
        server, registered, model = scoped_server
        result = _call(registered["ivy/listTests"], None)
        assert "tests" in result
        tests = result["tests"]
        assert len(tests) == 2
        # Sorted by testFile for determinism
        files = [t["testFile"] for t in tests]
        assert files == sorted(files)

    def test_list_entry_fields(self, scoped_server):
        server, registered, model = scoped_server
        result = _call(registered["ivy/listTests"], None)
        entry = next(
            t
            for t in result["tests"]
            if t["testFile"] == "/workspace/quic_client_test.ivy"
        )
        assert entry["testerRole"] == "client"
        assert entry["exportCount"] == 2
        assert entry["importCount"] == 1
        assert entry["includeCount"] == 3

    def test_list_empty_scopes(self):
        server, registered = _make_registered_handlers()
        server.indexer.requirement_graph = ScopedRequirementModel()
        result = _call(registered["ivy/listTests"], None)
        assert result["tests"] == []

    def test_list_no_scoped_model(self):
        server, registered = _make_registered_handlers()
        server.indexer.requirement_graph = RequirementGraph()
        result = _call(registered["ivy/listTests"], None)
        assert result["tests"] == []

    def test_list_includes_active_marker(self, scoped_server):
        server, registered, model = scoped_server
        model.set_active_test("/workspace/quic_client_test.ivy")
        result = _call(registered["ivy/listTests"], None)
        assert result["activeTest"] == "/workspace/quic_client_test.ivy"

    def test_list_no_active_test(self, scoped_server):
        server, registered, model = scoped_server
        result = _call(registered["ivy/listTests"], None)
        assert result["activeTest"] is None


# ---------------------------------------------------------------------------
# ivy/setActiveTest -- diagnostic refresh (Task 15)
# ---------------------------------------------------------------------------


class TestSetActiveTestDiagnosticRefresh:
    """Tests that ivy/setActiveTest refreshes diagnostics for open documents."""

    def test_successful_set_publishes_diagnostics(self, scoped_server):
        """Setting active test should trigger diagnostic publish for open docs."""
        server, registered, model = scoped_server

        mock_doc = MagicMock()
        mock_doc.uri = "file:///workspace/quic_stack.ivy"
        mock_doc.source = "action quic.send(x:t)\n"
        mock_doc.version = 1
        server.workspace.text_documents = {mock_doc.uri: mock_doc}

        with patch(
            "ivy_lsp.lsp.diagnostics.publisher.compute_diagnostics",
            return_value=[],
        ):
            params = _make_namedtuple_params(
                {
                    "testFile": "/workspace/quic_client_test.ivy",
                }
            )
            result = _call(registered["ivy/setActiveTest"], params)

        assert result["success"] is True
        server.text_document_publish_diagnostics.assert_called_once()

    def test_clear_active_test_publishes_diagnostics(self, scoped_server):
        """Clearing active test should also refresh diagnostics."""
        server, registered, model = scoped_server
        model.set_active_test("/workspace/quic_client_test.ivy")

        mock_doc = MagicMock()
        mock_doc.uri = "file:///workspace/quic_stack.ivy"
        mock_doc.source = "#lang ivy1.7\naction quic.send(x:t)\n"
        mock_doc.version = 1
        server.workspace.text_documents = {mock_doc.uri: mock_doc}

        with patch(
            "ivy_lsp.lsp.diagnostics.publisher.compute_diagnostics",
            return_value=[],
        ):
            params = _make_namedtuple_params({"testFile": None})
            result = _call(registered["ivy/setActiveTest"], params)

        assert result["success"] is True
        server.text_document_publish_diagnostics.assert_called_once()

    def test_failed_set_does_not_publish(self, scoped_server):
        """Setting unknown test should NOT trigger diagnostic publish."""
        server, registered, model = scoped_server

        params = _make_namedtuple_params(
            {
                "testFile": "/workspace/nonexistent.ivy",
            }
        )
        result = _call(registered["ivy/setActiveTest"], params)
        assert result["success"] is False
        server.text_document_publish_diagnostics.assert_not_called()

    def test_refresh_skips_non_file_uris(self, scoped_server):
        """Diagnostic refresh should only process file:// URIs."""
        server, registered, model = scoped_server

        mock_ivy = MagicMock()
        mock_ivy.uri = "file:///workspace/quic_stack.ivy"
        mock_ivy.source = "action quic.send(x:t)\n"
        mock_ivy.version = 1

        mock_untitled = MagicMock()
        mock_untitled.uri = "untitled:Untitled-1"
        mock_untitled.source = "some text"
        mock_untitled.version = 1

        server.workspace.text_documents = {
            mock_ivy.uri: mock_ivy,
            mock_untitled.uri: mock_untitled,
        }

        with patch(
            "ivy_lsp.lsp.diagnostics.publisher.compute_diagnostics",
            return_value=[],
        ) as mock_compute:
            params = _make_namedtuple_params(
                {
                    "testFile": "/workspace/quic_client_test.ivy",
                }
            )
            _call(registered["ivy/setActiveTest"], params)

        # compute_diagnostics called only for file:// URI, not untitled
        assert mock_compute.call_count == 1
        call_filepath = mock_compute.call_args[0][2]  # 3rd positional arg
        assert call_filepath == "/workspace/quic_stack.ivy"

    def test_no_workspace_text_documents_no_crash(self, scoped_server):
        """If workspace has no iterable text_documents, handler still succeeds."""
        server, registered, model = scoped_server
        # Don't set text_documents -- MagicMock auto-attr is not iterable,
        # so _refresh_open_diagnostics catches TypeError and returns.

        params = _make_namedtuple_params(
            {
                "testFile": "/workspace/quic_client_test.ivy",
            }
        )
        result = _call(registered["ivy/setActiveTest"], params)
        assert result["success"] is True

    def test_multiple_open_docs_all_refreshed(self, scoped_server):
        """All open file:// documents get refreshed, not just the first."""
        server, registered, model = scoped_server

        docs = {}
        for name in ("quic_stack.ivy", "quic_types.ivy", "quic_utils.ivy"):
            doc = MagicMock()
            doc.uri = f"file:///workspace/{name}"
            doc.source = f"# {name}\n"
            doc.version = 1
            docs[doc.uri] = doc
        server.workspace.text_documents = docs

        with patch(
            "ivy_lsp.lsp.diagnostics.publisher.compute_diagnostics",
            return_value=[],
        ):
            params = _make_namedtuple_params(
                {
                    "testFile": "/workspace/quic_client_test.ivy",
                }
            )
            _call(registered["ivy/setActiveTest"], params)

        assert server.text_document_publish_diagnostics.call_count == 3

    def test_each_open_documents_list_is_stored_and_asks_for_a_new_pull(
        self, scoped_server
    ):
        """The switch stores what it publishes, so a pull is answered the same."""
        server, registered, _model = scoped_server
        docs = {}
        for name in ("quic_stack.ivy", "quic_types.ivy"):
            doc = MagicMock()
            doc.source = f"# {name}\n"
            doc.version = 1
            doc.uri = f"file:///workspace/{name}"
            docs[doc.uri] = doc
        server.workspace.text_documents = docs

        def compute(_parser, source, *_rest):
            return [_diagnostic(source.strip())]

        with patch("ivy_lsp.lsp.diagnostics.publisher.compute_diagnostics", compute):
            params = _make_namedtuple_params(
                {"testFile": "/workspace/quic_client_test.ivy"}
            )
            _call(registered["ivy/setActiveTest"], params)

        for uri, doc in docs.items():
            entry = server.diagnostic_cache.get(uri)
            assert [d.message for d in entry.diagnostics] == [doc.source.strip()]
        assert server.ask_for_new_pull.call_count == 2

    def test_the_stored_and_pushed_list_carries_the_semantic_diagnostics(
        self, scoped_server
    ):
        """The switch's list holds what the semantic model finds, as an event's does."""
        server, registered, _model = scoped_server
        server.semantic_model = model_with_an_orphaned_tag("/workspace/quic_stack.ivy")
        server.parser = MagicMock()
        server.parser.parse.return_value = MagicMock(success=True, errors=[])
        doc = MagicMock()
        doc.source = "#lang ivy1.7\nrequire x > 0;  # [rfc9000:99.99]\n"
        doc.version = 1
        doc.uri = uri = "file:///workspace/quic_stack.ivy"
        server.workspace.text_documents = {uri: doc}

        params = _make_namedtuple_params(
            {"testFile": "/workspace/quic_client_test.ivy"}
        )
        _call(registered["ivy/setActiveTest"], params)

        stored = server.diagnostic_cache.get(uri).diagnostics
        published = server.text_document_publish_diagnostics.call_args.args[0]
        assert "ivy.rfc.orphanedTag" in [d.code for d in stored]
        assert published.diagnostics == stored

    def test_an_edit_during_the_refresh_leaves_the_entry_and_sends_no_push(
        self, scoped_server
    ):
        """A list made from text the client has edited since is not stored or pushed."""
        server, registered, _model = scoped_server
        uri = "file:///workspace/quic_stack.ivy"
        doc = MagicMock()
        doc.source = "# older\n"
        doc.version = 1
        doc.uri = uri
        server.workspace.text_documents = {uri: doc}
        newer = "# newer\n"

        def compute(_parser, source, *_rest):
            # The client edits while the list is made, and the edit's event stores.
            doc.source, doc.version = newer, 2
            server.diagnostic_cache.update_fast(uri, newer, [_diagnostic("newer")])
            return [_diagnostic(source.strip())]

        with patch("ivy_lsp.lsp.diagnostics.publisher.compute_diagnostics", compute):
            params = _make_namedtuple_params(
                {"testFile": "/workspace/quic_client_test.ivy"}
            )
            _call(registered["ivy/setActiveTest"], params)

        kept = server.diagnostic_cache.get_merged_for_text(uri, newer)
        assert kept is not None
        assert [d.message for d in kept[1]] == ["newer"]
        server.text_document_publish_diagnostics.assert_not_called()


# ---------------------------------------------------------------------------
# ivy/activeDocumentChanged (Task 16)
# ---------------------------------------------------------------------------


class TestActiveDocumentChangedRegistered:
    def test_handler_registered(self):
        _server, registered = _make_registered_handlers()
        assert "ivy/activeDocumentChanged" in registered


class TestActiveDocumentChanged:
    """Tests for ivy/activeDocumentChanged notification handler."""

    def test_opening_test_file_sets_active_test(self, scoped_server):
        """Opening a test file should auto-set it as active test."""
        server, registered, model = scoped_server
        assert model.get_active_scope() is None

        params = _make_namedtuple_params(
            {
                "uri": "file:///workspace/quic_client_test.ivy",
            }
        )
        _call(registered["ivy/activeDocumentChanged"], params)
        assert model.get_active_scope() is not None
        assert model.get_active_scope().test_file == "/workspace/quic_client_test.ivy"

    def test_opening_non_test_file_keeps_active_test(self, scoped_server):
        """Opening a non-test file should NOT clear the active test (sticky)."""
        server, registered, model = scoped_server
        model.set_active_test("/workspace/quic_client_test.ivy")

        params = _make_namedtuple_params(
            {
                "uri": "file:///workspace/quic_stack.ivy",
            }
        )
        _call(registered["ivy/activeDocumentChanged"], params)
        # Active test should still be quic_client_test.ivy
        assert model.get_active_scope() is not None
        assert model.get_active_scope().test_file == "/workspace/quic_client_test.ivy"

    def test_switching_between_test_files(self, scoped_server):
        """Opening a different test file should switch the active test."""
        server, registered, model = scoped_server
        model.set_active_test("/workspace/quic_client_test.ivy")

        params = _make_namedtuple_params(
            {
                "uri": "file:///workspace/quic_server_test.ivy",
            }
        )
        _call(registered["ivy/activeDocumentChanged"], params)
        assert model.get_active_scope().test_file == "/workspace/quic_server_test.ivy"
        assert model.get_active_scope().tester_role == "server"

    def test_no_scoped_model_no_crash(self):
        """Handler should not crash when graph is plain RequirementGraph."""
        server, registered = _make_registered_handlers()
        server.indexer.requirement_graph = RequirementGraph()

        params = _make_namedtuple_params(
            {
                "uri": "file:///workspace/test.ivy",
            }
        )
        # Should not raise
        _call(registered["ivy/activeDocumentChanged"], params)

    def test_no_indexer_no_crash(self):
        """Handler should not crash when indexer is missing."""
        server, registered = _make_registered_handlers()
        del server.indexer

        params = _make_namedtuple_params(
            {
                "uri": "file:///workspace/test.ivy",
            }
        )
        # Should not raise
        _call(registered["ivy/activeDocumentChanged"], params)

    def test_changed_test_triggers_diagnostic_refresh(self, scoped_server):
        """When active test changes, diagnostics should be refreshed."""
        server, registered, model = scoped_server
        mock_doc = MagicMock()
        mock_doc.uri = "file:///workspace/quic_stack.ivy"
        mock_doc.source = "action quic.send(x:t)\n"
        mock_doc.version = 1
        server.workspace.text_documents = {mock_doc.uri: mock_doc}

        with patch(
            "ivy_lsp.lsp.diagnostics.publisher.compute_diagnostics",
            return_value=[],
        ):
            params = _make_namedtuple_params(
                {
                    "uri": "file:///workspace/quic_client_test.ivy",
                }
            )
            _call(registered["ivy/activeDocumentChanged"], params)

        server.text_document_publish_diagnostics.assert_called()

    def test_same_test_no_redundant_refresh(self, scoped_server):
        """Re-opening the same test file should NOT refresh diagnostics."""
        server, registered, model = scoped_server
        model.set_active_test("/workspace/quic_client_test.ivy")

        params = _make_namedtuple_params(
            {
                "uri": "file:///workspace/quic_client_test.ivy",
            }
        )
        _call(registered["ivy/activeDocumentChanged"], params)
        server.text_document_publish_diagnostics.assert_not_called()

    def test_non_file_uri_ignored(self, scoped_server):
        """Non-file URIs (untitled, git) should be ignored."""
        server, registered, model = scoped_server
        model.set_active_test("/workspace/quic_client_test.ivy")

        params = _make_namedtuple_params(
            {
                "uri": "untitled:Untitled-1",
            }
        )
        _call(registered["ivy/activeDocumentChanged"], params)
        assert model.get_active_scope().test_file == "/workspace/quic_client_test.ivy"

    def test_none_params_no_crash(self):
        """Handler must not crash when pygls passes params=None."""
        server, registered = _make_registered_handlers()
        # Should not raise — getattr(None, "uri", None) returns None,
        # triggering the early return on the `not uri` guard.
        _call(registered["ivy/activeDocumentChanged"], None)


class TestNoneParamsGuards:
    """All custom handlers survive params=None (a pygls deserialization edge case)."""

    def test_set_active_test_none_params(self):
        server, registered = _make_registered_handlers()
        result = _call(registered["ivy/setActiveTest"], None)
        assert result["success"] is False
        assert "No params" in result["error"]

    def test_active_document_changed_none_params(self):
        server, registered = _make_registered_handlers()
        # Should return without error (handler returns None)
        _call(registered["ivy/activeDocumentChanged"], None)


# ---------------------------------------------------------------------------
# Messages without ``params``, through the real server
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def replies(tmp_path_factory):
    """What the real server answers, by request id, and its log.

    pygls's own structure hook refuses a custom message that omits ``params``, which
    JSON-RPC 2.0 allows. The server the entry point builds takes it.
    """
    test_file = {"textDocument": {"uri": "file:///workspace/test.ivy"}}
    messages: list[dict] = [
        {"method": "ivy/activeDocumentChanged"},
        {"id": 1, "method": "ivy/setActiveTest"},
        {"id": 2, "method": "ivy/setActiveTest", "params": None},
        {"id": 3, "method": "ivy/compile", "params": test_file},
    ]
    _returncode, files, _pid = run_lsp_child(
        tmp_path_factory.mktemp("messages"),
        hold="serve",
        stdin_bytes=b"".join(framed({"jsonrpc": "2.0", **m}) for m in messages),
        until_reply_to=3,
        sig=signal.SIGTERM,
    )
    return replies_of(files), files["log"].read_text()


class TestMessagesWithoutParams:
    """A custom message's ``params`` may be absent, null or an object."""

    @pytest.mark.parametrize("request_id", [1, 2], ids=["absent", "null"])
    def test_a_request_without_params_reaches_its_handler(self, replies, request_id):
        answers, _log = replies
        assert answers.get(request_id, {}).get("result") == {
            "success": False,
            "error": "No params provided",
        }

    def test_a_request_with_params_hands_them_over_as_objects(self, replies):
        """The handler reads ``params.textDocument.uri`` before anything else."""
        answers, _log = replies
        assert "result" in answers[3], answers[3]

    def test_a_notification_without_params_is_taken(self, replies):
        _answers, log = replies
        errors = [ln for ln in log.splitlines() if " ERROR: " in ln]
        assert [ln for ln in errors if " pygls." in ln] == []
