"""Ivy Language Server implementation."""

import asyncio
import concurrent.futures
import os
import threading
import time
import uuid
from typing import TYPE_CHECKING, Any, Optional

from lsprotocol import types as lsp
from pygls.capabilities import get_capability
from pygls.lsp.server import LanguageServer

# Apply pygls patches at import time (side-effect import).
import ivy_lsp.lsp.pygls_patches  # noqa: F401
from ivy_lsp import __version__
from ivy_lsp.core.diagnostics.modes import get_active_mode
from ivy_lsp.core.environment import record_ivy_install
from ivy_lsp.infra.observability import (
    LogCategory,
    LogEvent,
    StructuredLogAdapter,
    call_context,
    get_call_id,
    get_logger,
    get_session_logger,
)
from ivy_lsp.infra.observability.core import (
    ContextCopyingExecutor,
    Waits,
    use_context_copying_default_executor,
    waits_scope,
)
from ivy_lsp.lsp.bulk_orchestrator import BulkOrchestrationMixin
from ivy_lsp.lsp.server_setup import ServerSetupMixin
from ivy_lsp.lsp.ui.status import ServerStateTracker
from ivy_lsp.mcp.sdk_requirement import UnusableMcpError
from ivy_lsp.mcp.sidecar import SidecarNotServingError

if TYPE_CHECKING:
    from ivy_lsp.core.compilation.compiler_manager import CompilerManager
    from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer
    from ivy_lsp.core.semantic.analysis_pipeline import AnalysisPipeline
    from ivy_lsp.core.semantic.model import SemanticModel
    from ivy_lsp.core.workspace.context import WorkspaceContext
    from ivy_lsp.lsp.diagnostics.publisher import DiagnosticCache

logger = get_logger(__name__)
slog = StructuredLogAdapter(logger, {})

_PULL_REFRESH = "workspace/diagnostic/refresh"


_DOCUMENT_EDITS = frozenset(
    {"textDocument/didOpen", "textDocument/didChange", "textDocument/didSave"}
)
_REQUEST_CANCELLED = -32800


def _document_uri(params: Any) -> Optional[str]:
    """Return the URI of the document a request or notification names, if any."""
    document = getattr(params, "text_document", None)
    uri = getattr(document, "uri", None)
    return uri if isinstance(uri, str) else None


class _OpenRequest:
    """A request dispatched and not yet answered: what its end row needs."""

    def __init__(
        self,
        call_id: str,
        method: str,
        uri: Optional[str],
        started: float,
        waits: Waits,
    ) -> None:
        self.call_id = call_id
        self.method = method
        self.uri = uri
        self.started = started
        self.waits = waits

    def end(self, error: Any) -> None:
        """Write the ``request_end`` row for an answer carrying ``error`` (or none)."""
        if error is None:
            status = "ok"
        elif getattr(error, "code", None) == _REQUEST_CANCELLED:
            status = "cancelled"
        else:
            status = "error"
        payload: dict[str, Any] = {
            "parser_lock_ms": round(self.waits.parser_lock_ms, 2),
            "executor_ms": round(self.waits.executor_ms, 2),
        }
        if self.uri:
            payload["uri"] = self.uri
        get_session_logger().log_event(
            channel="lsp",
            event_type="request_end",
            name=self.method,
            status=status,
            duration_ms=(time.perf_counter() - self.started) * 1000,
            payload=payload,
            call_id=self.call_id,
        )


def _log_refused_refresh(future: "concurrent.futures.Future[None]") -> None:
    """Log at WARNING a refresh request the client failed or rejected.

    A client's error answer lands on the request's future, never as an
    exception at the send; a cancelled request is not a failure.
    """
    if future.cancelled():
        return
    error = future.exception()
    if error is not None:
        logger.warning("%s refused by the client: %s", _PULL_REFRESH, error)


class IvyLanguageServer(BulkOrchestrationMixin, ServerSetupMixin, LanguageServer):
    """Language server for Ivy formal specification files."""

    def __init__(self) -> None:
        """Initialize the Ivy language server and register features."""
        super().__init__(
            name="ivy-language-server",
            version=__version__,
        )
        # pygls runs threaded handlers in this pool; each job runs in the
        # context of the request that submitted it (ivy-lsp-performance 04, R13).
        self._thread_pool = ContextCopyingExecutor(max_workers=self._max_workers)
        self._install_audit_logging()
        self._indexer: "Optional[WorkspaceIndexer]" = None
        self._parser: "Optional[Any]" = None
        self._full_mode: bool = False
        self._semantic_model: "Optional[SemanticModel]" = None
        self._analysis_pipeline: "Optional[AnalysisPipeline]" = None
        self._bulk_analysis_cancel: threading.Event = threading.Event()
        self._shutdown_event: threading.Event = threading.Event()
        self.state_tracker: ServerStateTracker = ServerStateTracker()
        self._compiler_manager: "Optional[CompilerManager]" = None
        # The MCP sidecar's own compile manager, for ivy_assumptions: built at
        # the first such call on the sidecar (mcp/context.py), never otherwise.
        self.sidecar_compiler_manager: "Optional[CompilerManager]" = None
        self._last_active_uri: Optional[str] = None
        self._code_lens_enabled: bool = True
        self._rfc_coverage_enabled: bool = True
        self._client_supports_work_done_progress: bool = False
        self._initializing: bool = True
        self._ready_event: threading.Event = threading.Event()
        self._parser_ready_event: threading.Event = threading.Event()
        from ivy_lsp.lsp.diagnostics.publisher import DiagnosticCache

        self._diagnostic_cache: DiagnosticCache = DiagnosticCache()
        # Set while a refresh request is scheduled and not yet sent.
        self._pull_refresh_pending: bool = False
        # The loop pygls serves the client on, from initialize on: a thread of
        # this process (the MCP sidecar's tool calls) schedules work there.
        self.event_loop: Optional[asyncio.AbstractEventLoop] = None
        self._mcp_sidecar_thread: Optional[Any] = None
        self._mcp_sidecar_port: int = 0
        self._mcp_sidecar_port_file: Optional[str] = None
        self._mcp_sidecar_session_slot: Optional[str] = None
        self.__init_features()

    def _install_audit_logging(self) -> None:
        """Wrap pygls dispatch to log every incoming LSP request/notification.

        Also wraps ``text_document_publish_diagnostics``, through which every
        diagnostic push goes: a client whose handshake declares pull support
        reads its diagnostics by request, so every push to it is withheld;
        any other client (Claude Code declares no pull support and takes
        pushes) is sent what the active diagnostic mode shows of the push,
        and that is what is counted and logged.
        """
        self._request_counts: dict = {}
        self._diagnostics_published_count: int = 0
        self._diagnostic_pull_count: int = 0
        # When each document was last opened, changed or saved, by URI
        # (``time.perf_counter()``): a publish row's delay starts there.
        self._document_touched_at: dict[str, float] = {}

        protocol = self.protocol
        _original_handle_request = protocol._handle_request
        _original_handle_notification = protocol._handle_notification

        server_ref = self

        # A request's start row is written at dispatch and its end row when
        # its response is sent: pygls answers every request, whatever kind of
        # handler serves it, through ``_send_response`` (ivy-lsp-performance 04, R1).
        _original_send_response = protocol._send_response
        open_requests: dict = {}

        def _audited_handle_request(msg_id, method_name, params):
            base_call_id = (
                f"req-{method_name.replace('/', '_')}-{uuid.uuid4().hex[:10]}"
            )
            uri = _document_uri(params)
            with call_context(base_call_id), waits_scope() as waits:
                server_ref._request_counts[method_name] = (
                    server_ref._request_counts.get(method_name, 0) + 1
                )
                open_requests[msg_id] = _OpenRequest(
                    base_call_id, method_name, uri, time.perf_counter(), waits
                )
                get_session_logger().log_event(
                    channel="lsp",
                    event_type="request_start",
                    name=method_name,
                    status="started",
                    payload={"uri": uri} if uri else None,
                    call_id=base_call_id,
                )
                slog.info(
                    "LSP request",
                    extra={
                        "event": LogEvent(
                            LogCategory.ACTIVITY,
                            "audit",
                            {"call_id": base_call_id, "method": method_name},
                        )
                    },
                )
                if method_name == "textDocument/diagnostic":
                    server_ref._diagnostic_pull_count += 1
                return _original_handle_request(msg_id, method_name, params)

        def _audited_send_response(msg_id, result=None, error=None):
            try:
                return _original_send_response(msg_id, result, error)
            finally:
                request = open_requests.pop(msg_id, None)
                if request is not None:
                    request.end(error)

        def _audited_handle_notification(method_name, params):
            call_id = f"notif-{method_name.replace('/', '_')}-{uuid.uuid4().hex[:10]}"
            uri = _document_uri(params)
            if uri is not None and method_name in _DOCUMENT_EDITS:
                server_ref._document_touched_at[uri] = time.perf_counter()
            with call_context(call_id):
                server_ref._request_counts[method_name] = (
                    server_ref._request_counts.get(method_name, 0) + 1
                )
                slog.debug(
                    "LSP notification",
                    extra={
                        "event": LogEvent(
                            LogCategory.ACTIVITY,
                            "audit",
                            {
                                "call_id": get_call_id(),
                                "method": method_name,
                            },
                        )
                    },
                )
                get_session_logger().log_event(
                    channel="lsp",
                    event_type="notification",
                    name=method_name,
                    status="ok",
                    payload={"uri": uri} if uri else None,
                    call_id=get_call_id(),
                )
                return _original_handle_notification(method_name, params)

        protocol._handle_request = _audited_handle_request  # type: ignore[assignment]
        protocol._send_response = _audited_send_response  # type: ignore[assignment]
        protocol._handle_notification = (  # type: ignore[assignment]
            _audited_handle_notification
        )

        # Wrap diagnostic publishing: withhold pushes from a client that pulls;
        # to any other, send what the diagnostic mode shows, and count and log
        # what is sent
        _original_publish = self.text_document_publish_diagnostics

        def _tracked_publish(params):
            if server_ref.pull_client:
                logger.debug(
                    "publishDiagnostics withheld -> uri=%s (the client pulls)",
                    params.uri,
                )
                return None
            # A new object: the caller's list can be the diagnostic cache's own.
            params = lsp.PublishDiagnosticsParams(
                uri=params.uri,
                version=params.version,
                diagnostics=get_active_mode().shown(params.diagnostics or ()),
            )
            server_ref._diagnostics_published_count += 1
            diag_count = len(params.diagnostics) if params.diagnostics else 0
            logger.debug(
                "publishDiagnostics -> uri=%s, count=%d", params.uri, diag_count
            )
            try:
                if diag_count > 0:
                    error_count = sum(
                        1
                        for d in params.diagnostics
                        if d.severity == lsp.DiagnosticSeverity.Error
                    )
                    slog.info(
                        "Diagnostics published",
                        extra={
                            "event": LogEvent(
                                LogCategory.DIAGNOSTIC,
                                "publish",
                                {
                                    "call_id": get_call_id(),
                                    "uri": params.uri,
                                    "count": diag_count,
                                    "errors": error_count,
                                },
                            )
                        },
                    )
            except Exception:
                logger.debug("Audit logging failed in _tracked_publish", exc_info=True)
            try:
                result = _original_publish(params)
                logger.debug("publishDiagnostics delivered successfully")
                touched = server_ref._document_touched_at.get(params.uri)
                get_session_logger().log_event(
                    channel="lsp",
                    event_type="publish",
                    name="textDocument/publishDiagnostics",
                    status="ok",
                    duration_ms=(
                        (time.perf_counter() - touched) * 1000
                        if touched is not None
                        else None
                    ),
                    payload={
                        "uri": params.uri,
                        "diagnostics": diag_count,
                        "errors": sum(
                            1
                            for d in params.diagnostics or ()
                            if d.severity == lsp.DiagnosticSeverity.Error
                        ),
                    },
                    call_id=get_call_id(),
                )
                return result
            except Exception:
                logger.warning(
                    "publishDiagnostics FAILED for %s", params.uri, exc_info=True
                )
                raise

        self.text_document_publish_diagnostics = (  # type: ignore[assignment]
            _tracked_publish
        )

    def audit_summary(self) -> dict:
        """Return the session's request counts, delivered pushes and pulls.

        Returns:
            A dict with ``request_counts`` (calls per LSP method),
            ``diagnostics_published`` (pushes delivered to the client) and
            ``diagnostic_pull_requests`` (``textDocument/diagnostic`` requests
            received).
        """
        return {
            "request_counts": dict(self._request_counts),
            "diagnostics_published": self._diagnostics_published_count,
            "diagnostic_pull_requests": self._diagnostic_pull_count,
        }

    def _declared_capability(self, field: str) -> Any:
        """Return the handshake's value at dotted *field*, None when undeclared."""
        try:
            capabilities = self.client_capabilities
        except AttributeError:
            # The protocol holds no capabilities until the initialize request
            # sets them: a server never initialised has declared nothing.
            return None
        # get_capability reads a None hop anywhere on the path as undeclared.
        return get_capability(capabilities, field)

    # -- Public property accessors ---

    @property
    def pull_client(self) -> bool:
        """Whether the client's handshake declares pull diagnostics support."""
        return self._declared_capability("text_document.diagnostic") is not None

    @property
    def refresh_client(self) -> bool:
        """Whether the client accepts ``workspace/diagnostic/refresh`` requests."""
        return (
            self._declared_capability("workspace.diagnostics.refresh_support") is True
        )

    def log_diagnostics_channel(self) -> None:
        """Log, at INFO, the channel the client's handshake chose for diagnostics.

        A client that declares pull support is pushed nothing, so one that
        declared it and never pulls gets no diagnostic at all. Each withheld
        push is logged at DEBUG only; this one record names the channel, and
        whether the client takes refresh requests, at the default log level.
        """
        pull = self.pull_client
        refresh = self.refresh_client
        slog.info(
            "Diagnostics go to this client by %s; %s",
            "pull" if pull else "push",
            (
                "it takes refresh requests"
                if refresh
                else "it does not take refresh requests"
            ),
            extra={
                "event": LogEvent(
                    LogCategory.MILESTONE,
                    "startup",
                    {"pull_client": pull, "refresh_client": refresh},
                )
            },
        )

    def ask_for_new_pull(self) -> None:
        """Ask a client that pulls diagnostics to pull them again.

        A client that pulls asks for a document's diagnostics on its own events
        only, so a store it did not cause reaches it only through a
        ``workspace/diagnostic/refresh`` request. Only a client that declares
        refresh support is sent one. The request goes out on the next turn of
        the event loop, and every ask made before then shares it. A client's
        rejection, or a send that raises, is logged at WARNING. An ask made
        off the event loop sends nothing and is logged at WARNING: the
        protocol's stream is written from the loop only.
        """
        if not self.refresh_client or self._pull_refresh_pending:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            logger.warning("%s not sent: asked off the event loop", _PULL_REFRESH)
            return
        self._pull_refresh_pending = True
        loop.call_soon(self._send_pull_refresh)

    def _send_pull_refresh(self) -> None:
        """Send the refresh request the asks of one loop turn share."""
        self._pull_refresh_pending = False
        try:
            future = self.workspace_diagnostic_refresh(None)
        except Exception:
            logger.warning("%s could not be sent", _PULL_REFRESH, exc_info=True)
            return
        future.add_done_callback(_log_refused_refresh)

    @property
    def indexer(self) -> "Optional[WorkspaceIndexer]":
        """Public accessor for the workspace indexer."""
        return self._indexer

    @property
    def parser(self) -> "Optional[Any]":
        """Public accessor for the Ivy parser."""
        return self._parser

    @property
    def full_mode(self) -> bool:
        """Whether the server is running in full (Z3) mode."""
        return self._full_mode

    @property
    def semantic_model(self) -> "Optional[SemanticModel]":
        """Public accessor for the semantic model."""
        return self._semantic_model

    @property
    def analysis_pipeline(self) -> "Optional[AnalysisPipeline]":
        """Public accessor for the analysis pipeline."""
        return self._analysis_pipeline

    @property
    def compiler_manager(self) -> "Optional[CompilerManager]":
        """Public accessor for the compiler manager."""
        return self._compiler_manager

    @property
    def diagnostic_cache(self) -> "DiagnosticCache":
        """Public accessor for the pull-diagnostics cache."""
        return self._diagnostic_cache

    @property
    def initializing(self) -> bool:
        """Whether the server is currently initializing."""
        return self._initializing

    @property
    def client_supports_work_done_progress(self) -> bool:
        """Whether the client's handshake declares work-done progress support."""
        return self._client_supports_work_done_progress

    @property
    def last_active_uri(self) -> Optional[str]:
        """The document ``workspace/symbol`` scopes its answer by, if any.

        Set when the client opens or changes a document, or asks for its symbols,
        references, a hover, a definition or an implementation; by no other request.
        """
        return self._last_active_uri

    @last_active_uri.setter
    def last_active_uri(self, uri: Optional[str]) -> None:
        self._last_active_uri = uri

    @property
    def bulk_analysis_cancel(self) -> threading.Event:
        """Public accessor for the bulk analysis cancel event."""
        return self._bulk_analysis_cancel

    @property
    def shutdown_event(self) -> threading.Event:
        """The event set at the shutdown request.

        It is also set when the server's loop ends while a background worker or a
        recompile runs, and when a write to the client fails.
        """
        return self._shutdown_event

    @property
    def parser_ready_event(self) -> threading.Event:
        """The event set once set-up has made the parser, or has ended."""
        return self._parser_ready_event

    @property
    def workspace_context(self) -> "Optional[WorkspaceContext]":
        """The workspace context set-up made, None before set-up makes it."""
        return getattr(self, "_workspace_context", None)

    @property
    def workspace_root(self) -> str:
        """The indexer's absolute workspace root, "" before set-up makes the indexer."""
        indexer = self.indexer
        return "" if indexer is None else indexer.workspace_root

    @property
    def exclude_paths(self) -> tuple[str, ...]:
        """The folders the project excludes, () before set-up makes the indexer."""
        indexer = self.indexer
        return () if indexer is None else indexer.resolver.exclude_paths

    @property
    def code_lens_enabled(self) -> bool:
        """Whether code lenses are shown.

        The ``codeLens.enabled`` initialization option; on by default.
        """
        return self._code_lens_enabled

    @property
    def rfc_coverage_enabled(self) -> bool:
        """Whether code lenses show RFC coverage.

        The ``codeLens.rfcCoverage`` initialization option; on by default.
        """
        return self._rfc_coverage_enabled

    @property
    def mcp_sidecar_port_file(self) -> Optional[tuple[str, int]]:
        """The sidecar's port file and the port written in it, or None.

        None until ``start_mcp_sidecar`` succeeds and again after
        ``_stop_mcp_sidecar``. The sidecar host removes exactly this path
        (engine-landing ticket 43, ruling 1).
        """
        if self._mcp_sidecar_port_file is None:
            return None
        return self._mcp_sidecar_port_file, self._mcp_sidecar_port

    @property
    def mcp_sidecar_session_slot(self) -> Optional[tuple[str, int]]:
        """The sidecar's session slot and the port written in it, or None.

        None until ``start_mcp_sidecar`` succeeds for a host whose parent is a
        confirmed Claude Code process, and again after ``_stop_mcp_sidecar``.
        The sidecar host removes exactly this path, as it does the port file.
        """
        if self._mcp_sidecar_session_slot is None:
            return None
        return self._mcp_sidecar_session_slot, self._mcp_sidecar_port

    def start_mcp_sidecar(self) -> None:
        """Start the MCP HTTP sidecar in a daemon thread.

        Should be called before ``start_io()`` so the sidecar is ready
        when the LSP client connects. The sidecar serves on a port the
        operating system picks, which its slots carry.
        """
        # Record this process's Ivy install before the port file exists: once
        # it does, delegated tool calls run here and the install gate reads
        # this record, long before _setup_indexer re-records with the detected
        # root. The root is the one the sidecar's context falls back to
        # (mcp/sidecar.py). Never raises.
        record_ivy_install(
            "lsp", workspace_root=os.environ.get("IVY_WORKSPACE_ROOT") or os.getcwd()
        )
        try:
            from ivy_lsp.mcp.sidecar import start_mcp_http_thread

            thread, actual_port, port_file, session_slot = start_mcp_http_thread(self)
            self._mcp_sidecar_thread = thread
            self._mcp_sidecar_port = actual_port
            self._mcp_sidecar_port_file = port_file
            self._mcp_sidecar_session_slot = session_slot
            logger.info("MCP sidecar started on port %d", actual_port)
        except UnusableMcpError as exc:
            # mcp is installed, so its own message and no "missing dependency".
            logger.info(
                "MCP sidecar not available (%s) — MCP tools will not be "
                "served via HTTP",
                exc,
            )
        except ImportError as exc:
            logger.info(
                "MCP sidecar not available (missing dependency: %s) — "
                "MCP tools will not be served via HTTP",
                exc,
            )
        except SidecarNotServingError as exc:
            # The sidecar thread has logged its own error, with the traceback.
            logger.warning(
                "MCP sidecar not started (%s) — MCP tools will not be served "
                "via HTTP; no port slot written",
                exc,
            )
        except Exception:
            logger.warning("MCP sidecar failed to start", exc_info=True)

    def _stop_mcp_sidecar(self) -> None:
        """Clean up MCP sidecar resources on shutdown.

        Removes exactly the files the sidecar wrote, the port file and the
        session slot, each only while it still names this sidecar's port: a
        later host may have rewritten either one.
        """
        if self._mcp_sidecar_thread is None:
            return
        from ivy_lsp.mcp.sidecar import _remove_port_file

        for path in (self._mcp_sidecar_port_file, self._mcp_sidecar_session_slot):
            if path is None:
                continue
            if not _remove_port_file(path, self._mcp_sidecar_port):
                logger.debug(
                    "MCP port file %s left in place: missing, unreadable, or "
                    "no longer naming port %d",
                    path,
                    self._mcp_sidecar_port,
                )
        # Daemon thread will die when the process exits
        self._mcp_sidecar_thread = None
        self._mcp_sidecar_port = 0
        self._mcp_sidecar_port_file = None
        self._mcp_sidecar_session_slot = None

    def __init_features(self):
        # -- Feature registration (below) ---
        from ivy_lsp.lsp import (
            code_action,
            commands,
            completion,
            document_highlight,
            document_symbols,
            rename,
            signature_help,
            visualization,
            workspace_symbols,
        )
        from ivy_lsp.lsp.diagnostics import publisher as diagnostics
        from ivy_lsp.lsp.navigation import (
            call_hierarchy,
            definition,
            hover,
            implementation,
            references,
        )
        from ivy_lsp.lsp.ui import code_lens, folding_range, monitoring, selection_range

        document_symbols.register(self)
        workspace_symbols.register(self)
        definition.register(self)
        document_highlight.register(self)
        references.register(self)
        rename.register(self)
        selection_range.register(self)
        signature_help.register(self)
        hover.register(self)
        completion.register(self)
        # Called when set-up ends: publishes again, in full, the documents
        # whose diagnostics were made while set-up ran.
        self._replay_opens_from_set_up = diagnostics.register(self)
        code_action.register(self)
        code_lens.register(self)
        commands.register(self)
        folding_range.register(self)
        monitoring.register(self)
        visualization.register(self)
        implementation.register(self)
        call_hierarchy.register(self)

        @self.feature(lsp.INITIALIZE)
        def on_initialize(params: lsp.InitializeParams) -> None:
            logger.info("initialize request received (process startup complete)")
            # The first handler on pygls's loop: from here its default
            # executor runs each job in its submitter's context (R13).
            self.event_loop = asyncio.get_running_loop()
            use_context_copying_default_executor(self.event_loop)
            opts = params.initialization_options or {}
            if isinstance(opts, dict):
                code_lens_opts = opts.get("codeLens", {})
                if isinstance(code_lens_opts, dict):
                    self._code_lens_enabled = code_lens_opts.get("enabled", True)
                    self._rfc_coverage_enabled = code_lens_opts.get("rfcCoverage", True)

            # Check if the client supports work-done progress tokens.
            # If not, the server won't attempt to create progress tokens
            # (avoids JsonRpcMethodNotFound errors from clients like
            # Claude Code / MCP that don't handle
            # window/workDoneProgress/create).
            try:
                general = getattr(params.capabilities, "general", None)
                if general is not None:
                    # LSP 3.16+ client capabilities
                    wdp = getattr(general, "work_done_progress", None)
                    # Explicit check: if client has no work_done_progress
                    # capability, we need to also check window capability
                    if wdp is True:
                        self._client_supports_work_done_progress = True
                if not self._client_supports_work_done_progress:
                    window = getattr(params.capabilities, "window", None)
                    if window is not None:
                        wdp = getattr(window, "work_done_progress", None)
                        if wdp is True:
                            self._client_supports_work_done_progress = True
            except Exception:
                logger.debug(
                    "Failed to check client work-done progress capability",
                    exc_info=True,
                )

            logger.info(
                "initializationOptions: codeLens.enabled=%s, "
                "codeLens.rfcCoverage=%s, "
                "client.workDoneProgress=%s",
                self._code_lens_enabled,
                self._rfc_coverage_enabled,
                self._client_supports_work_done_progress,
            )

        @self.feature(lsp.INITIALIZED)
        @self.thread()
        def on_initialized(params: lsp.InitializedParams) -> None:
            init_start = time.time()
            try:
                slog.info(
                    "Server initialized",
                    extra={"event": LogEvent(LogCategory.MILESTONE, "startup")},
                )
                # Install the LSP log bridge early so that indexing
                # milestones (file count, symbol count, deep-index stats)
                # are forwarded as window/logMessage to the client.
                self._install_lsp_log_handler()
                # After the bridge, so the client's own log shows it too.
                self.log_diagnostics_channel()
                self._setup_indexer()
                mode = "full" if self._full_mode else "light"
                self.window_log_message(
                    lsp.LogMessageParams(
                        type=lsp.MessageType.Info,
                        message=f"Ivy LSP running in {mode} mode",
                    )
                )
                slog.info(
                    "Running in %s mode",
                    mode,
                    extra={
                        "event": LogEvent(
                            LogCategory.MILESTONE,
                            "startup",
                            {"mode": mode},
                        )
                    },
                )
            except Exception:
                logger.exception("on_initialized failed")
                self.window_show_message(
                    lsp.ShowMessageParams(
                        type=lsp.MessageType.Error,
                        message="Ivy LSP: Initialization failed. "
                        "Code intelligence features may not be available. "
                        "Check the Ivy Language Server output for details.",
                    )
                )
            finally:
                self._initializing = False
                self._parser_ready_event.set()
                self._ready_event.set()
                self._send_server_ready_notification(init_start)
                self._replay_opens_from_set_up()

        @self.feature(lsp.SHUTDOWN)
        def on_shutdown(params) -> None:
            slog.info(
                "Session audit summary",
                extra={
                    "event": LogEvent(
                        LogCategory.DIAGNOSTIC,
                        "summary",
                        self.audit_summary(),
                    )
                },
            )
            self._shutdown_event.set()
            self._bulk_analysis_cancel.set()
            if self._indexer is not None:
                self._indexer.request_stop()
            if self._compiler_manager is not None:
                self._compiler_manager.shutdown()
            if self.sidecar_compiler_manager is not None:
                self.sidecar_compiler_manager.shutdown()
            self._stop_mcp_sidecar()
            self._cleanup_staging()
            from ivy_lsp.infra.utils.async_subprocess import kill_all_registered

            kill_all_registered()
