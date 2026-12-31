"""Centralized observability package for the Ivy LSP server.

Re-exports the public API from submodules for convenient single-source imports:
``from ivy_lsp.infra.observability import get_logger, timed_phase, ...``
"""

from ivy_lsp.infra.observability.core import (
    LogCategory,
    LogEvent,
    StructuredLogAdapter,
    _log_session_event,
    apply_subsystem_levels,
    call_context,
    describe_logging_config,
    enable_package_instrumentation,
    ensure_call_id,
    get_call_id,
    get_logger,
    instrument_function,
    instrument_module_functions,
    log_phase,
    timed_phase,
)
from ivy_lsp.infra.observability.handlers import (
    DebugTracer,
    ShownMessages,
    ToolTraceContext,
    get_tracer,
    init_tracer,
    reset_tracer,
    trace_tool,
)
from ivy_lsp.infra.observability.session import (
    SessionEventLogger,
    SessionJsonLogHandler,
    get_session_id,
    get_session_id_with_source,
    get_session_logger,
    install_session_jsonl_handler,
    pin_session_id,
    pinned_session_id,
    reset_session_jsonl_handler,
    reset_session_logger,
    reset_session_pin,
    resolve_session_log_dir,
    workspace_hash,
)

__all__ = [
    # core
    "LogCategory",
    "LogEvent",
    "StructuredLogAdapter",
    "_log_session_event",
    "apply_subsystem_levels",
    "call_context",
    "describe_logging_config",
    "enable_package_instrumentation",
    "ensure_call_id",
    "get_call_id",
    "get_logger",
    "instrument_function",
    "instrument_module_functions",
    "log_phase",
    "timed_phase",
    # handlers
    "DebugTracer",
    "ShownMessages",
    "ToolTraceContext",
    "get_tracer",
    "init_tracer",
    "reset_tracer",
    "trace_tool",
    # session
    "SessionEventLogger",
    "SessionJsonLogHandler",
    "workspace_hash",
    "get_session_id",
    "get_session_id_with_source",
    "get_session_logger",
    "install_session_jsonl_handler",
    "pin_session_id",
    "pinned_session_id",
    "reset_session_jsonl_handler",
    "reset_session_logger",
    "reset_session_pin",
    "resolve_session_log_dir",
]
