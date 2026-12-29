"""No module under ``ivy_lsp/lsp/`` or ``ivy_lsp/mcp/`` uses a server's private name.

A feature handler or an MCP tool that reads or writes ``server._x`` is tied to how
the language server stores its state, not to a public member of it. This file finds
every such use from the syntax tree of each module under the two folders, and drives
the public members that they have for it.

A use is counted on an object called ``server``, ``_server``, ``srv``,
``lsp_server``, ``language_server``, ``server_proxy`` or ``_lsp_server_ref``, be it a
local name or an attribute such as ``self.server`` or ``ctx._lsp_server_ref``, in two
forms:

- ``_x`` read or written directly, as ``server._x``;
- ``_x`` given as text, as ``getattr(server, "_x")``, and to ``setattr``,
  ``hasattr`` or ``delattr`` too. A name that is not written in the call, such as
  a loop variable, cannot be read here, so it is counted as ``<computed>``,
  whatever it holds.

A public name given as text is checked too: the language server must have it. A
default hides a misspelt one, which then reads as a server that lacks the member.

Not counted, so a pass does not say that no private attribute is reached:

- a mixin's own ``self._x``;
- any other way to name an attribute, such as ``operator.attrgetter`` or
  ``vars(server)``;
- any other local name for the server, such as the ``server_ref`` that
  ``server.py`` gives its own closures;
- a module outside the two folders.
"""

from __future__ import annotations

import ast
import asyncio
import errno
import inspect
import io
import logging
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from lsprotocol import types as lsp
from pygls.lsp.server import LanguageServer
from pygls.protocol.json_rpc import JsonRPCProtocol

import ivy_lsp
from ivy_lsp.core import protocols
from ivy_lsp.core.parsing.symbols import IvySymbol, SymbolTable
from ivy_lsp.lsp.lsp_log_handler import LspLogHandler
from ivy_lsp.lsp.navigation.library_lookup import LibraryLookup
from ivy_lsp.lsp.pygls_patches import apply_patches
from ivy_lsp.lsp.server import IvyLanguageServer
from ivy_lsp.lsp.ui import code_lens

pytestmark = pytest.mark.unit

_PACKAGE_DIR = Path(ivy_lsp.__file__).resolve().parent
_SCANNED = ("lsp", "mcp")
_SERVER_NAMES = frozenset(
    {
        "server",
        "_server",
        "srv",
        "lsp_server",
        "language_server",
        "server_proxy",
        "_lsp_server_ref",
    }
)
_BY_TEXT = frozenset({"getattr", "setattr", "hasattr", "delattr"})
_COMPUTED = "<computed>"


def _is_private(name: str) -> bool:
    return name.startswith("_") and not name.startswith("__")


def _is_server(node: ast.expr) -> bool:
    if isinstance(node, ast.Name):
        return node.id in _SERVER_NAMES
    return isinstance(node, ast.Attribute) and node.attr in _SERVER_NAMES


def _name_given_as_text(node: ast.AST) -> str | None:
    """Return the server attribute *node* names by text, if it is such a call."""
    if not (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _BY_TEXT
        and len(node.args) >= 2
        and _is_server(node.args[0])
    ):
        return None
    name = node.args[1]
    if isinstance(name, ast.Constant) and isinstance(name.value, str):
        return name.value
    return _COMPUTED


def _reaches(tree: ast.AST) -> list[tuple[int, str]]:
    """Return the line and name of each private use of the server in *tree*."""
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and _is_server(node.value):
            name = node.attr
        else:
            name = _name_given_as_text(node)
        if name is not None and (name == _COMPUTED or _is_private(name)):
            found.append((node.lineno, name))
    return sorted(found)


def _modules() -> dict[str, ast.Module]:
    return {
        path.relative_to(_PACKAGE_DIR).as_posix(): ast.parse(
            path.read_text(encoding="utf-8"), filename=str(path)
        )
        for folder in _SCANNED
        for path in sorted((_PACKAGE_DIR / folder).rglob("*.py"))
    }


def test_the_scan_finds_each_form():
    tree = ast.parse(
        "server._a = 1\n"
        "self.server._b()\n"
        "seen = srv._c\n"
        "server.indexer._not_the_servers\n"
        "self._own\n"
        "server.public\n"
        "getattr(server, '_d', None)\n"
        "setattr(self.server, '_e', 1)\n"
        "hasattr(srv, '_f') and delattr(srv, '_g')\n"
        "getattr(server, name, None)\n"
        "getattr(server, 'public', None)\n"
        "getattr(self, '_own', None)\n"
        "getattr(server.indexer, '_not_the_servers', None)\n"
    )
    assert _reaches(tree) == [
        (1, "_a"),
        (2, "_b"),
        (3, "_c"),
        (7, "_d"),
        (8, "_e"),
        (9, "_f"),
        (9, "_g"),
        (10, _COMPUTED),
    ]


@pytest.mark.parametrize(
    "receiver",
    [
        "server",
        "server_proxy",
        "lsp_server",
        "ctx._lsp_server_ref",
    ],
)
def test_the_scan_knows_each_name_the_mcp_side_gives_the_server(receiver):
    tree = ast.parse(
        f"{receiver}._a\n"
        f"{receiver}._b = 1\n"
        f"getattr({receiver}, '_c', None)\n"
        f"{receiver}.public\n"
    )
    assert _reaches(tree) == [(1, "_a"), (2, "_b"), (3, "_c")]


def test_no_module_uses_a_private_attribute_of_the_server():
    reached = [
        f"{module}:{line} -> {name}"
        for module, tree in _modules().items()
        for line, name in _reaches(tree)
    ]
    assert not reached, (
        "use a public member of IvyServerProtocol instead, and add it there if it "
        "is missing; write its name in the call, not in a variable:\n"
        + "\n".join(reached)
    )


def test_the_server_has_every_member_a_module_names_by_text():
    members = set(dir(IvyLanguageServer()))
    unknown = [
        f"{module}:{node.lineno} -> {name}"
        for module, tree in _modules().items()
        for node in ast.walk(tree)
        if (name := _name_given_as_text(node)) is not None
        and name != _COMPUTED
        and name not in members
    ]
    assert not unknown, "the language server has no such member:\n" + "\n".join(unknown)


def test_the_server_protocol_declares_public_members_the_server_has():
    tree = ast.parse(Path(protocols.__file__).read_text(encoding="utf-8"))
    (declaration,) = (
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "IvyServerProtocol"
    )
    members = {
        item.target.id if isinstance(item, ast.AnnAssign) else item.name
        for item in declaration.body
        if isinstance(item, (ast.AnnAssign, ast.FunctionDef))
    }
    assert {
        "client_supports_work_done_progress",
        "code_lens_enabled",
        "incremental_stats",
        "last_active_uri",
        "make_progress_callback",
        "parser_ready_event",
        "rfc_coverage_enabled",
        "shutdown_event",
        "sidecar_compiler_manager",
        "workspace_context",
        "workspace_root",
    } <= members
    assert not [name for name in members if name.startswith("_")]
    server = IvyLanguageServer()
    assert not [name for name in members if name not in dir(server)]


def _shake_hands(
    server: IvyLanguageServer, options: dict | None = None, **capabilities
) -> None:
    """Run *server*'s ``initialize`` for a client with *options* and *capabilities*."""
    params = lsp.InitializeParams(
        capabilities=lsp.ClientCapabilities(**capabilities),
        initialization_options=options,
    )
    handler, args, _ = next(server.protocol.lsp_initialize(params))
    handler(*args)


def _scope(server: IvyLanguageServer) -> tuple:
    """Return the file and the workspace ``workspace/symbol`` scopes its answer by."""
    workspace_symbol = server.protocol.fm.features[lsp.WORKSPACE_SYMBOL]
    with (
        patch.object(IvyLanguageServer, "indexer", SimpleNamespace(resolver=None)),
        patch(
            "ivy_lsp.lsp.workspace_symbols.compute_workspace_symbols",
            return_value=[],
        ) as compute,
    ):
        asyncio.run(workspace_symbol(lsp.WorkspaceSymbolParams(query="cid")))
    return compute.call_args.args[2:4]


@pytest.mark.parametrize(
    "method",
    [
        lsp.TEXT_DOCUMENT_DID_OPEN,
        lsp.TEXT_DOCUMENT_DID_CHANGE,
        lsp.TEXT_DOCUMENT_DOCUMENT_SYMBOL,
        lsp.TEXT_DOCUMENT_REFERENCES,
        lsp.TEXT_DOCUMENT_HOVER,
        lsp.TEXT_DOCUMENT_DEFINITION,
        lsp.TEXT_DOCUMENT_IMPLEMENTATION,
    ],
)
def test_workspace_symbol_is_scoped_by_the_document_a_handler_named(method, tmp_path):
    path = tmp_path / "quic_types.ivy"
    text = "#lang ivy1.7\ntype cid\n"
    path.write_text(text, encoding="utf-8")
    server = IvyLanguageServer()
    # documentSymbol waits for the parser, which no set-up makes here.
    server.parser_ready_event.set()

    async def _send() -> None:
        _shake_hands(server)
        document = lsp.TextDocumentItem(path.as_uri(), "ivy", 1, text)
        server.workspace.put_text_document(document)
        params = SimpleNamespace(
            text_document=document,
            position=lsp.Position(line=1, character=5),
            context=lsp.ReferenceContext(include_declaration=True),
        )
        await server.protocol.fm.features[method](params)

    assert _scope(server) == (None, None)
    asyncio.run(_send())
    assert _scope(server) == (str(path), None)


def test_workspace_symbol_reads_the_workspace_of_the_context_set_up_made():
    server = IvyLanguageServer()
    assert server.workspace_context is None
    selection = SimpleNamespace(active_group="quic")
    server._workspace_context = SimpleNamespace(active_workspace=selection)
    assert _scope(server) == (None, selection)


def test_the_workspace_root_is_the_one_of_the_indexer_set_up_makes():
    server = IvyLanguageServer()
    assert server.workspace_root == ""
    indexer = SimpleNamespace(workspace_root="/ws")
    with patch.object(IvyLanguageServer, "indexer", indexer):
        assert server.workspace_root == "/ws"


def test_the_incremental_stats_are_those_of_the_bulk_pass(tmp_path):
    server = IvyLanguageServer()
    assert server.incremental_stats is None
    stale = SimpleNamespace(
        protocol="quic",
        index_dir=str(tmp_path / ".ivy-index"),
        staleness=SimpleNamespace(status="stale_minor", file_changes=[]),
    )
    server._workspace_context = SimpleNamespace(protocol_indexes={"quic": stale})
    server._semantic_model_from_cache = True
    server._indexer = SimpleNamespace(
        covered_files=lambda: ["/ws/a.ivy"], requirement_graph=None
    )
    server._analysis_pipeline = SimpleNamespace(record_restarted=lambda: False)
    server._start_bulk_analysis()
    for thread in threading.enumerate():
        if thread.name == "ivy-bulk-analysis":
            thread.join(timeout=30)
    assert server.incremental_stats == {
        "incremental_t1t2": True,
        "outcome": "all_hash_clean",
        "files_reanalyzed": 0,
        "files_from_cache": 1,
    }


def test_the_shutdown_request_ends_the_sidecars_compile_manager():
    server = IvyLanguageServer()
    assert server.sidecar_compiler_manager is None
    ended = []
    server.sidecar_compiler_manager = SimpleNamespace(
        shutdown=lambda: ended.append(True)
    )
    with patch("ivy_lsp.infra.utils.async_subprocess.kill_all_registered"):
        server.protocol.fm.features[lsp.SHUTDOWN](None)
    assert ended == [True]


def test_the_library_lookup_reads_the_context_set_up_made():
    server = IvyLanguageServer()
    assert LibraryLookup.of_server(server) is None
    table = SymbolTable()
    declared = IvySymbol("tcp", lsp.SymbolKind.Object, (3, 0, 3, 3), "/lib/tcp.ivy")
    table.add_symbol(declared)
    server._workspace_context = SimpleNamespace(
        protocol_indexes={"quic": SimpleNamespace(library_table=table)}
    )
    lookup = LibraryLookup.of_server(server)
    assert lookup is not None
    assert lookup.symbols(None) == [declared]


def test_document_symbol_waits_for_the_parser_set_up_makes(monkeypatch):
    server = IvyLanguageServer()
    waited = []

    def _parser_is_made(timeout) -> bool:
        waited.append(timeout)
        server.parser_ready_event.set()
        return True

    async def _request() -> None:
        _shake_hands(server)
        document = lsp.TextDocumentItem("file:///ws/a.ivy", "ivy", 1, "type cid\n")
        server.workspace.put_text_document(document)
        ask = server.protocol.fm.features[lsp.TEXT_DOCUMENT_DOCUMENT_SYMBOL]
        for _ in range(2):
            await ask(lsp.DocumentSymbolParams(text_document=document))

    monkeypatch.setattr(server.parser_ready_event, "wait", _parser_is_made)
    asyncio.run(_request())
    # The second request finds the event set and does not wait.
    assert len(waited) == 1


def test_set_up_sets_the_parser_ready_event_before_it_makes_the_indexer(
    tmp_path, monkeypatch
):
    class _Stop(Exception):
        """Ends set-up at the indexer."""

    monkeypatch.chdir(tmp_path)
    server = IvyLanguageServer()
    ready = []

    def _note_the_parser(*_args) -> None:
        ready.append(server.parser_ready_event.is_set())

    def _note_the_indexer(*_args) -> None:
        ready.append(server.parser_ready_event.is_set())
        raise _Stop

    async def _start() -> None:
        _shake_hands(server)

    asyncio.run(_start())
    with (
        patch.object(server, "_configure_activity_logging"),
        patch.object(server, "_create_resolver", return_value=(object(), "/ws")),
        patch("ivy_lsp.lsp.server_setup.record_ivy_install"),
        patch.object(server, "_create_parser", side_effect=_note_the_parser),
        patch.object(server, "_load_offline_indexes_background"),
        patch.object(server, "_create_indexer", side_effect=_note_the_indexer),
        pytest.raises(_Stop),
    ):
        server._setup_indexer()
    assert ready == [False, True]


@pytest.mark.parametrize(
    ("options", "computed", "reads_the_model"),
    [
        (None, True, True),
        ({"codeLens": {"enabled": False}}, False, None),
        ({"codeLens": {"rfcCoverage": False}}, True, False),
    ],
)
def test_the_clients_code_lens_options_reach_the_handler(
    options, computed, reads_the_model
):
    server = IvyLanguageServer()
    model = object()

    async def _request() -> None:
        _shake_hands(server, options)
        document = lsp.TextDocumentItem("file:///ws/a.ivy", "ivy", 1, "type cid\n")
        server.workspace.put_text_document(document)
        await server.protocol.fm.features[lsp.TEXT_DOCUMENT_CODE_LENS](
            lsp.CodeLensParams(text_document=document)
        )

    with (
        patch.object(IvyLanguageServer, "indexer", SimpleNamespace(resolver=None)),
        patch.object(IvyLanguageServer, "semantic_model", model),
        patch(
            "ivy_lsp.lsp.ui.code_lens.compute_code_lenses", return_value=[]
        ) as compute,
    ):
        asyncio.run(_request())
    assert compute.called is computed
    if computed:
        assert (compute.call_args.args[3] is model) is reads_the_model


def test_a_server_without_the_code_lens_options_shows_every_lens():
    handlers = {}
    model = object()
    server = SimpleNamespace(
        feature=lambda method: lambda fn: handlers.setdefault(method, fn),
        workspace=SimpleNamespace(
            get_text_document=lambda _uri: SimpleNamespace(source="type cid\n")
        ),
        indexer=object(),
        semantic_model=model,
    )
    code_lens.register(server)
    params = lsp.CodeLensParams(lsp.TextDocumentIdentifier("file:///ws/a.ivy"))
    with patch.object(
        code_lens, "compute_code_lenses", return_value=["a lens"]
    ) as compute:
        answer = asyncio.run(handlers[lsp.TEXT_DOCUMENT_CODE_LENS](params))
    assert answer == ["a lens"]
    assert compute.call_args.args[3] is model


def test_the_shutdown_request_sets_the_shutdown_event():
    server = IvyLanguageServer()
    assert server.shutdown_event is not server.bulk_analysis_cancel
    server.bulk_analysis_cancel.set()
    assert not server.shutdown_event.is_set()
    with patch("ivy_lsp.infra.utils.async_subprocess.kill_all_registered"):
        server.protocol.fm.features[lsp.SHUTDOWN](None)
    assert server.shutdown_event.is_set()


class _LostClient:
    """A client's end that is gone: every write fails with *error*."""

    def __init__(self, error: Exception) -> None:
        self.error = error
        self.writes = 0

    def write(self, data: bytes) -> None:
        self.writes += 1
        raise self.error

    def close(self) -> None:
        pass


_LOST_CLIENTS = pytest.mark.parametrize(
    "error",
    [
        BrokenPipeError(errno.EPIPE, "Broken pipe"),
        OSError(errno.EIO, "Input/output error"),
        ValueError("write to closed file"),
    ],
    ids=["broken-pipe", "os-error", "closed-file"],
)


@pytest.fixture
def unrepaired_pygls(monkeypatch):
    """Give one test pygls's own methods, without the engine's repairs of them."""
    for name in ("set_writer", "_handle_response"):
        method = inspect.unwrap(getattr(JsonRPCProtocol, name))
        monkeypatch.setattr(JsonRPCProtocol, name, method)


def _repaired_methods() -> tuple:
    return JsonRPCProtocol._handle_response, JsonRPCProtocol.set_writer


@_LOST_CLIENTS
def test_a_failed_write_stops_the_servers_background_work(error, caplog):
    server = IvyLanguageServer()
    client = _LostClient(error)
    server.protocol.set_writer(client)
    assert not server.shutdown_event.is_set()
    for _ in range(2):
        server.protocol.notify("ivy/serverReady", {})
    assert client.writes == 1
    assert server.shutdown_event.is_set()
    assert server.bulk_analysis_cancel.is_set()
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_a_failed_write_stops_the_indexer_and_the_compile_manager_once():
    server = IvyLanguageServer()
    stopped = []
    indexer = SimpleNamespace(request_stop=lambda: stopped.append("indexer"))
    compiler = SimpleNamespace(shutdown=lambda: stopped.append("compiler"))
    server.protocol.set_writer(_LostClient(BrokenPipeError()))
    with (
        patch.object(IvyLanguageServer, "indexer", indexer),
        patch.object(IvyLanguageServer, "compiler_manager", compiler),
    ):
        for _ in range(2):
            server.protocol.notify("ivy/serverReady", {})
    assert stopped == ["indexer", "compiler"]


@pytest.mark.parametrize("include_headers", [True, False])
def test_the_guarded_writer_keeps_the_choice_of_headers(include_headers):
    protocol = IvyLanguageServer().protocol
    client = io.BytesIO()
    protocol.set_writer(client, include_headers=include_headers)
    protocol.notify("ivy/serverReady", {})
    assert b"ivy/serverReady" in client.getvalue()
    assert (b"Content-Length" in client.getvalue()) is include_headers


def _lost_client_lines(caplog) -> list[tuple[int, str]]:
    """Return the level and text of each line the guard of a lost client logged."""
    return [
        (r.levelno, r.getMessage())
        for r in caplog.records
        if r.name == apply_patches.__module__
    ]


def _lost_client_line(error: Exception) -> tuple[int, str]:
    return (
        logging.INFO,
        f"Writing to the client failed ({type(error).__name__}: {error}); "
        "nothing more is sent to it",
    )


@_LOST_CLIENTS
def test_a_failed_write_of_a_server_without_these_events_is_no_error(error, caplog):
    server = LanguageServer("other", "1")
    server.protocol.set_writer(_LostClient(error))
    with caplog.at_level(logging.DEBUG, logger=apply_patches.__module__):
        assert server.protocol.writer.write(b"{}") == 2
    # One line says that the client is lost; nothing else is logged.
    assert _lost_client_lines(caplog) == [_lost_client_line(error)]
    assert caplog.records[0].exc_info is None


@pytest.mark.parametrize("pygls_logs", [False, True])
def test_the_line_on_a_lost_client_is_not_written_to_it(pygls_logs, caplog):
    """The editor's log handler sends each line through the writer that failed.

    With pygls's own log on, the first write is the handler's: it sends pygls's
    line about the message before the message itself is written.
    """
    error = BrokenPipeError(errno.EPIPE, "Broken pipe")
    server = IvyLanguageServer()
    client = _LostClient(error)
    server.protocol.set_writer(client)
    handler = LspLogHandler(server)
    root = logging.getLogger()
    root.addHandler(handler)
    try:
        with (
            caplog.at_level(
                logging.INFO if pygls_logs else logging.WARNING, logger="pygls"
            ),
            # Last: it sets the level of what caplog itself keeps, too.
            caplog.at_level(logging.INFO, logger=apply_patches.__module__),
            patch.object(
                server, "window_log_message", wraps=server.window_log_message
            ) as sent,
        ):
            server.protocol.notify("ivy/serverReady", {})
    finally:
        root.removeHandler(handler)
    assert client.writes == 1
    assert _lost_client_lines(caplog) == [_lost_client_line(error)]
    (message,) = [call.args[0].message for call in sent.call_args_list]
    # The handler did try to send: the guard's line, or pygls's before it.
    assert message.startswith(
        "Sending data" if pygls_logs else "Writing to the client failed"
    )


def test_two_writes_that_fail_at_once_are_one_lost_client(caplog):
    """A write that is under way when another one fails says nothing more."""
    server = IvyLanguageServer()

    class _BothFail(_LostClient):
        def write(self, data: bytes) -> None:
            if self.writes == 0:
                self.writes += 1
                server.protocol.writer.write(b"another thread's")
            super().write(data)

    error = BrokenPipeError(errno.EPIPE, "Broken pipe")
    client = _BothFail(error)
    server.protocol.set_writer(client)
    with caplog.at_level(logging.INFO, logger=apply_patches.__module__):
        server.protocol.notify("ivy/serverReady", {})
    assert client.writes == 3
    assert _lost_client_lines(caplog) == [_lost_client_line(error)]


@pytest.mark.parametrize(
    "answer",
    [{"result": []}, {"error": {"code": -32603, "message": "no"}}],
    ids=["result", "error"],
)
def test_a_response_to_a_cancelled_request_is_ignored(answer):
    protocol = IvyLanguageServer().protocol
    protocol.set_writer(io.BytesIO())
    asked = lsp.ConfigurationParams(items=[])
    late, live = (
        protocol.send_request(lsp.WORKSPACE_CONFIGURATION, asked, msg_id=msg_id)
        for msg_id in ("late", "live")
    )
    late.cancel()
    for msg_id in ("late", "live"):
        message = {"jsonrpc": "2.0", "id": msg_id, **answer}
        protocol.handle_message(protocol.structure_message(message))
    assert late.cancelled()
    # A request that still waits gets its answer.
    assert live.done()
    assert (live.exception() is None) is ("result" in answer)


@pytest.mark.usefixtures("unrepaired_pygls")
@pytest.mark.parametrize(
    ("version", "repaired"),
    [
        ("1.3.1", False),
        ("2.0.0", True),
        ("2.1.1", True),
        ("2.9.0", True),
        ("3.0.0", False),
    ],
)
def test_pygls_is_repaired_on_every_2_x_version(version, repaired, monkeypatch, caplog):
    own = _repaired_methods()
    monkeypatch.setattr("importlib.metadata.version", lambda _name: version)
    apply_patches()
    assert [now is not was for now, was in zip(_repaired_methods(), own)] == [
        repaired
    ] * 2
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_a_second_repair_of_pygls_changes_nothing(caplog):
    first = _repaired_methods()
    apply_patches()
    assert _repaired_methods() == first
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


@pytest.mark.usefixtures("unrepaired_pygls")
def test_a_repair_that_raises_is_warned_about(monkeypatch, caplog):
    own = _repaired_methods()
    monkeypatch.setitem(sys.modules, "pygls.protocol.json_rpc", None)
    apply_patches()
    assert _repaired_methods() == own
    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) == 2
    assert all("pygls.protocol.json_rpc" in str(r.exc_info[1]) for r in warnings)


def _other_parameters(self, message):
    """Stand in for a method of pygls that takes other parameters."""


def _other_response(self, msg_id, result=None, error=None):
    """Stand in for a ``_handle_response`` that settles no future."""


def _other_writer(self, writer, include_headers=True):
    """Stand in for a ``set_writer`` that keeps its writer elsewhere."""


def _other_send(self, data):
    """Stand in for a ``_send_data`` that writes to something else."""


def _other_init(self, server, converter):
    """Stand in for an ``__init__`` that keeps no server."""


@pytest.mark.usefixtures("unrepaired_pygls")
@pytest.mark.parametrize(
    ("method", "changed", "difference"),
    [
        ("_handle_response", None, "is not a function"),
        ("_handle_response", _other_parameters, "takes (self, message), not"),
        (
            "_handle_response",
            _other_response,
            "does not use _request_futures, set_exception, set_result",
        ),
        ("set_writer", None, "is not a function"),
        ("set_writer", _other_parameters, "takes (self, message), not"),
        ("set_writer", _other_writer, "does not use writer"),
        ("_send_data", _other_send, "does not use writer, write"),
        ("__init__", _other_init, "does not use _server"),
    ],
)
def test_pygls_is_left_as_it_is_where_it_looks_different(
    method, changed, difference, monkeypatch, caplog
):
    monkeypatch.setattr(JsonRPCProtocol, method, changed)
    own = _repaired_methods()
    apply_patches()
    left = [now is was for now, was in zip(_repaired_methods(), own)]
    # The other repair does not depend on this method, so it is applied.
    responses = method == "_handle_response"
    assert left == [responses, not responses]
    (warning,) = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert f"JsonRPCProtocol.{method} {difference}" in warning.getMessage()


@pytest.mark.parametrize("supported", [True, False])
def test_the_server_says_whether_the_client_supports_work_done_progress(supported):
    server = IvyLanguageServer()

    async def _start() -> None:
        _shake_hands(
            server, window=lsp.WindowClientCapabilities(work_done_progress=supported)
        )

    asyncio.run(_start())

    assert server.client_supports_work_done_progress is supported


def test_the_progress_callback_reports_nothing_once_the_server_shuts_down():
    server = IvyLanguageServer()

    async def _start() -> None:
        _shake_hands(
            server, window=lsp.WindowClientCapabilities(work_done_progress=True)
        )

    asyncio.run(_start())
    with (
        patch.object(IvyLanguageServer, "work_done_progress") as progress,
        patch("ivy_lsp.infra.utils.async_subprocess.kill_all_registered"),
    ):
        callback = server.make_progress_callback("Ivy", "{total} files", "Done")
        callback(1, 3, "/ws/a.ivy")
        assert progress.report.call_count == 1
        server.protocol.fm.features[lsp.SHUTDOWN](None)
        callback(2, 3, "/ws/b.ivy")
        callback(3, 3, "/ws/c.ivy")
    assert progress.report.call_count == 1
    progress.end.assert_not_called()
