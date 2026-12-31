"""Observability primitives: correlation, structured logs, timing, instrumentation.

Consolidates ivy_lsp.correlation, ivy_lsp.structured_logging, and the
original ivy_lsp.observability into a single module, with the one place that
sets each subsystem's log level.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import importlib
import inspect
import json
import logging
import pkgutil
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
from functools import wraps
from typing import (
    Any,
    Callable,
    Dict,
    Generator,
    MutableMapping,
    Optional,
    Tuple,
    TypeVar,
    cast,
)

from ivy_lsp.infra.observability.footprint import peak_rss_bytes

# ---------------------------------------------------------------------------
# 1. Correlation context
# ---------------------------------------------------------------------------

_call_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "ivy_lsp_call_id",
    default=None,
)


def get_call_id() -> str | None:
    """Return the current correlation id, if one is set."""
    return _call_id_var.get()


def ensure_call_id(prefix: str = "call") -> str:
    """Return the active correlation id, creating one if missing."""
    current = _call_id_var.get()
    if current:
        return current
    created = f"{prefix}-{uuid.uuid4().hex[:12]}"
    _call_id_var.set(created)
    return created


@contextmanager
def call_context(
    call_id: str | None = None, *, prefix: str = "call"
) -> Generator[str, None, None]:
    """Temporarily set the current correlation id within a context."""
    resolved = call_id or f"{prefix}-{uuid.uuid4().hex[:12]}"
    token = _call_id_var.set(resolved)
    try:
        yield resolved
    finally:
        _call_id_var.reset(token)


@dataclass
class Waits:
    """The time a call, a request or a phase spent waiting, summed over its threads.

    A wait added to a scope is added to every scope around it as well, so a
    parser-lock wait inside a phase counts for the phase and for its call.
    """

    executor_ms: float = 0.0
    parser_lock_ms: float = 0.0
    parent: Optional["Waits"] = field(default=None, repr=False)
    _add_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, kind: str, ms: float) -> None:
        """Add ``ms`` to the ``kind`` total of this scope and every enclosing one."""
        scope: Optional[Waits] = self
        while scope is not None:
            with scope._add_lock:
                setattr(scope, kind, getattr(scope, kind) + ms)
            scope = scope.parent


_waits_var: contextvars.ContextVar[Waits | None] = contextvars.ContextVar(
    "ivy_lsp_waits",
    default=None,
)


@contextmanager
def waits_scope() -> Generator[Waits, None, None]:
    """Collect the waits of the block's work, on any thread its context reaches."""
    waits = Waits(parent=_waits_var.get())
    token = _waits_var.set(waits)
    try:
        yield waits
    finally:
        _waits_var.reset(token)


def add_wait(kind: str, ms: float) -> None:
    """Add a wait of ``ms`` to the current scope, if the running context has one."""
    waits = _waits_var.get()
    if waits is not None:
        waits.add(kind, ms)


class ContextCopyingExecutor(concurrent.futures.ThreadPoolExecutor):
    """A thread pool whose jobs run in their submitter's context.

    The copy carries the call id and the waits scope into the worker thread,
    and each job adds the time it waited in the queue to ``executor_ms``.
    """

    def submit(
        self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any
    ) -> "concurrent.futures.Future[Any]":
        """Schedule ``fn(*args, **kwargs)`` in a copy of the caller's context."""
        context = contextvars.copy_context()
        queued = time.perf_counter()

        def run() -> Any:
            add_wait("executor_ms", (time.perf_counter() - queued) * 1000)
            return fn(*args, **kwargs)

        return super().submit(context.run, run)


def use_context_copying_default_executor(loop: asyncio.AbstractEventLoop) -> None:
    """Give ``loop`` a default executor that runs each job in its submitter's context.

    asyncio's own default pool copies no context, so a call id and its waits
    scope would not reach ``run_in_executor(None, …)`` work. The size and the
    thread names are asyncio's own.
    """
    loop.set_default_executor(ContextCopyingExecutor(thread_name_prefix="asyncio"))


# ---------------------------------------------------------------------------
# 2. Structured logging primitives
# ---------------------------------------------------------------------------


class LogCategory(str, Enum):
    """Categories used to classify structured log events."""

    MILESTONE = "MIL"
    ACTIVITY = "ACT"
    DIAGNOSTIC = "DIA"
    PERFORMANCE = "PER"


@dataclass
class LogEvent:
    """A structured log event carrying a category, phase, and data payload."""

    category: LogCategory
    phase: str = ""
    data: Dict[str, Any] = field(default_factory=dict)


class StructuredLogAdapter(logging.LoggerAdapter):  # type: ignore[type-arg]
    """Logging adapter that formats messages with category and phase prefixes."""

    def process(
        self, msg: str, kwargs: MutableMapping[str, Any]
    ) -> Tuple[str, MutableMapping[str, Any]]:
        """Prepend category/phase prefix and append JSON data to msg."""
        extra = kwargs.get("extra", {})
        event: Optional[LogEvent] = extra.pop("event", None)
        if event is None:
            return msg, kwargs

        if event.phase:
            prefix = f"[{event.category.value}:{event.phase}]"
        else:
            prefix = f"[{event.category.value}]"

        if event.data:
            try:
                data_str = json.dumps(event.data, default=str)
            except (TypeError, ValueError):
                data_str = str(event.data)
            formatted = f"{prefix} {msg} | {data_str}"
        else:
            formatted = f"{prefix} {msg}"

        return formatted, kwargs


# ---------------------------------------------------------------------------
# 3. Observability helpers (timing, instrumentation)
# ---------------------------------------------------------------------------

F = TypeVar("F", bound=Callable[..., Any])
_WRAPPED_ATTR = "__ivy_lsp_instrumented__"


def _log_session_event(
    *,
    channel: str,
    event_type: str,
    name: str,
    status: str,
    duration_ms: float | None = None,
    payload: dict[str, Any] | None = None,
    call_id: str | None = None,
) -> None:
    try:
        from ivy_lsp.infra.observability.session import get_session_logger

        get_session_logger().log_event(
            channel=channel,
            event_type=event_type,
            name=name,
            status=status,
            duration_ms=duration_ms,
            payload=payload,
            call_id=call_id,
        )
    except Exception:
        # Observability must not affect protocol behavior.
        pass


def log_phase(
    logger: logging.Logger,
    *,
    category: LogCategory,
    phase: str,
    message: str,
    data: dict[str, Any] | None = None,
    level: int = logging.INFO,
) -> None:
    """Emit one structured log event with current correlation context."""
    call_id = get_call_id()
    payload: dict[str, Any] = dict(data or {})
    if call_id and "call_id" not in payload:
        payload["call_id"] = call_id
    StructuredLogAdapter(logger, {}).log(
        level,
        message,
        extra={"event": LogEvent(category, phase, payload)},
    )


@dataclass
class PhaseEnd:
    """What a timed phase's end row says beyond its duration.

    The block adds ``fields`` to the end row's payload and may set
    ``status`` in place of ``ok`` (the deep index's ``interrupted``).
    """

    call_id: str
    fields: Dict[str, Any] = field(default_factory=dict)
    status: str | None = None


@contextmanager
def timed_phase(
    logger: logging.Logger,
    *,
    category: LogCategory,
    phase: str,
    name: str,
    channel: str = "core",
    payload: dict[str, Any] | None = None,
) -> Generator[PhaseEnd, None, None]:
    """Time a code block and emit start/success/failure events.

    A phase outside any call gets its own ``phase-…`` id and resets it on
    exit, as ``call_context`` does; a phase inside a call keeps the call's id.
    The end row, whether ok or error, carries the yielded ``PhaseEnd``'s
    fields, the process's peak resident memory and the block's parser-lock
    wait (its own waits scope, nested in any around it).
    """
    call_id = _call_id_var.get()
    token = None
    if not call_id:
        call_id = f"phase-{uuid.uuid4().hex[:12]}"
        token = _call_id_var.set(call_id)
    waits = Waits(parent=_waits_var.get())
    waits_token = _waits_var.set(waits)
    end = PhaseEnd(call_id)
    start = time.perf_counter()
    base_payload = dict(payload or {})
    base_payload["call_id"] = call_id
    try:
        log_phase(
            logger,
            category=category,
            phase=phase,
            message=f"{name} started",
            data=base_payload,
            level=logging.DEBUG,
        )
        _log_session_event(
            channel=channel,
            event_type="phase",
            name=name,
            status="start",
            payload=base_payload,
            call_id=call_id,
        )

        try:
            yield end
        except asyncio.CancelledError:
            # A cancel is no Exception; its end row says so, because a start
            # row with no end reads as a hang (ivy-lsp-performance 14).
            _log_session_event(
                channel=channel,
                event_type="phase",
                name=name,
                status="cancelled",
                duration_ms=(time.perf_counter() - start) * 1000,
                payload={
                    **end.fields,
                    "peak_rss_bytes": peak_rss_bytes(),
                    "parser_lock_ms": round(waits.parser_lock_ms, 2),
                },
                call_id=call_id,
            )
            raise
        except Exception as exc:
            elapsed = (time.perf_counter() - start) * 1000
            err_payload = dict(base_payload)
            err_payload.update(
                {
                    "duration_ms": round(elapsed, 2),
                    "error": type(exc).__name__,
                }
            )
            log_phase(
                logger,
                category=category,
                phase=phase,
                message=f"{name} failed",
                data=err_payload,
                level=logging.WARNING,
            )
            _log_session_event(
                channel=channel,
                event_type="phase",
                name=name,
                status="error",
                duration_ms=elapsed,
                payload={
                    **end.fields,
                    "error": type(exc).__name__,
                    "peak_rss_bytes": peak_rss_bytes(),
                    "parser_lock_ms": round(waits.parser_lock_ms, 2),
                },
                call_id=call_id,
            )
            raise

        elapsed = (time.perf_counter() - start) * 1000
        done_payload = dict(base_payload)
        done_payload["duration_ms"] = round(elapsed, 2)
        log_phase(
            logger,
            category=category,
            phase=phase,
            message=f"{name} completed",
            data=done_payload,
            level=logging.INFO,
        )
        _log_session_event(
            channel=channel,
            event_type="phase",
            name=name,
            status=end.status or "ok",
            duration_ms=elapsed,
            payload={
                **end.fields,
                "peak_rss_bytes": peak_rss_bytes(),
                "parser_lock_ms": round(waits.parser_lock_ms, 2),
            },
            call_id=call_id,
        )
    finally:
        _waits_var.reset(waits_token)
        if token is not None:
            _call_id_var.reset(token)


def timed_calls(name: str, *, phase: str, channel: str) -> Callable[[F], F]:
    """Make every call of the decorated function a timed phase named *name*.

    Unlike :func:`instrument_function`, the deep-trace mode's decorator, it
    times nested calls too and names the phase by *name* alone.

    Args:
        name: The phase rows' name.
        phase: The structured log lines' phase.
        channel: The phase rows' channel.

    Returns:
        The decorator.
    """

    def _decorator(func: F) -> F:
        module_logger = logging.getLogger(func.__module__)

        @wraps(func)
        def _wrapper(*args: Any, **kwargs: Any) -> Any:
            with timed_phase(
                module_logger,
                category=LogCategory.PERFORMANCE,
                phase=phase,
                name=name,
                channel=channel,
            ):
                return func(*args, **kwargs)

        return cast(F, _wrapper)

    return _decorator


class OpenPhase:
    """A phase whose end row is written by whoever finishes its run, on any thread.

    ``timed_phase`` times a block; a run that submits work and finishes in a
    completion callback (the bulk Tier 3 compile) opens one of these at its
    start and ends it once, where it finishes.
    """

    def __init__(
        self, name: str, *, channel: str, payload: dict[str, Any] | None = None
    ) -> None:
        """Write the phase's start row under the running call id, or a new phase id."""
        self.name = name
        self.channel = channel
        self.call_id = get_call_id() or f"phase-{uuid.uuid4().hex[:12]}"
        self._started = time.perf_counter()
        _log_session_event(
            channel=channel,
            event_type="phase",
            name=name,
            status="start",
            payload={**(payload or {}), "call_id": self.call_id},
            call_id=self.call_id,
        )

    def end(self, status: str = "ok", **fields: Any) -> None:
        """Write the end row: its status, its duration, *fields* and peak memory."""
        _log_session_event(
            channel=self.channel,
            event_type="phase",
            name=self.name,
            status=status,
            duration_ms=(time.perf_counter() - self._started) * 1000,
            payload={**fields, "peak_rss_bytes": peak_rss_bytes()},
            call_id=self.call_id,
        )


_instrument_tls = threading.local()


def instrument_function(
    *,
    category: LogCategory = LogCategory.ACTIVITY,
    phase: str = "function",
    channel: str = "core",
) -> Callable[[F], F]:
    """Decorator that emits timing + status for sync and async callables.

    Uses a thread-local depth counter to prevent cross-function recursion:
    only the outermost instrumented call emits ``timed_phase``; nested
    instrumented calls execute directly without timing/logging overhead.
    """

    def _decorator(func: F) -> F:
        module_logger = logging.getLogger(func.__module__)
        name = f"{func.__module__}.{func.__qualname__}"

        if inspect.iscoroutinefunction(func):

            @wraps(func)
            async def _async_wrapper(*args: Any, **kwargs: Any) -> Any:
                depth = getattr(_instrument_tls, "depth", 0)
                if depth > 0:
                    return await cast(Callable[..., Any], func)(*args, **kwargs)
                _instrument_tls.depth = depth + 1
                try:
                    with timed_phase(
                        module_logger,
                        category=category,
                        phase=phase,
                        name=name,
                        channel=channel,
                    ):
                        return await cast(Callable[..., Any], func)(*args, **kwargs)
                finally:
                    _instrument_tls.depth = depth

            return cast(F, _async_wrapper)

        @wraps(func)
        def _sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            depth = getattr(_instrument_tls, "depth", 0)
            if depth > 0:
                return cast(Callable[..., Any], func)(*args, **kwargs)
            _instrument_tls.depth = depth + 1
            try:
                with timed_phase(
                    module_logger,
                    category=category,
                    phase=phase,
                    name=name,
                    channel=channel,
                ):
                    return cast(Callable[..., Any], func)(*args, **kwargs)
            finally:
                _instrument_tls.depth = depth

        return cast(F, _sync_wrapper)

    return _decorator


def _already_wrapped(obj: Any) -> bool:
    return bool(getattr(obj, _WRAPPED_ATTR, False))


def _mark_wrapped(obj: Any) -> None:
    try:
        setattr(obj, _WRAPPED_ATTR, True)
    except Exception:
        pass


def instrument_module_functions(
    module: Any,
    *,
    category: LogCategory = LogCategory.ACTIVITY,
    phase: str = "deep-trace",
    channel: str = "core",
) -> int:
    """Wrap module functions and class methods with deep instrumentation.

    Returns the number of wrapped callables.
    """
    wrapped = 0
    module_name = getattr(module, "__name__", "")
    module_dict = getattr(module, "__dict__", {})

    for name, obj in list(module_dict.items()):
        if name.startswith("__") and name.endswith("__"):
            continue

        if inspect.isfunction(obj) and getattr(obj, "__module__", "") == module_name:
            if _already_wrapped(obj):
                continue
            decorated = instrument_function(
                category=category,
                phase=phase,
                channel=channel,
            )(obj)
            _mark_wrapped(decorated)
            setattr(module, name, decorated)
            wrapped += 1
            continue

        if inspect.isclass(obj) and getattr(obj, "__module__", "") == module_name:
            for meth_name, meth in list(vars(obj).items()):
                if meth_name.startswith("__") and meth_name.endswith("__"):
                    continue
                if isinstance(meth, (staticmethod, classmethod)):
                    continue
                if not inspect.isfunction(meth):
                    continue
                if _already_wrapped(meth):
                    continue
                decorated_meth = instrument_function(
                    category=category,
                    phase=phase,
                    channel=channel,
                )(meth)
                _mark_wrapped(decorated_meth)
                setattr(obj, meth_name, decorated_meth)
                wrapped += 1

    return wrapped


def enable_package_instrumentation(
    package_name: str,
    *,
    category: LogCategory = LogCategory.ACTIVITY,
    phase: str = "deep-trace",
    channel: str = "core",
) -> dict[str, int]:
    """Import and instrument a package and all its submodules.

    Intended for opt-in debugging where broad function-level tracing is needed.
    """
    logger = logging.getLogger(__name__)
    package = importlib.import_module(package_name)
    modules_scanned = 0
    callables_wrapped = 0

    # Modules that form the instrumentation/logging infrastructure.
    # Wrapping these creates circular calls because the wrappers
    # themselves use timed_phase -> log_phase -> get_session_logger
    # -> get_config, so any module in that call chain must be excluded.
    own = (f"{package_name}.infra.observability", f"{package_name}.infra.config")

    def _is_own(module_name: str) -> bool:
        return any(module_name == o or module_name.startswith(f"{o}.") for o in own)

    callables_wrapped += instrument_module_functions(
        package,
        category=category,
        phase=phase,
        channel=channel,
    )
    modules_scanned += 1

    pkg_path = getattr(package, "__path__", None)
    if pkg_path is None:
        return {"modules": modules_scanned, "wrapped": callables_wrapped}

    prefix = f"{package_name}."
    for mod_info in pkgutil.walk_packages(pkg_path, prefix=prefix):
        mod_name = mod_info.name
        # Skip tests, caches, and generated pycache paths.
        if ".__pycache__" in mod_name or mod_name.endswith(".__main__"):
            continue
        if _is_own(mod_name):
            logger.debug("Skipping self-instrumentation for %s", mod_name)
            continue
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            logger.debug("Skipping instrumentation import failure for %s", mod_name)
            continue
        modules_scanned += 1
        callables_wrapped += instrument_module_functions(
            mod,
            category=category,
            phase=phase,
            channel=channel,
        )

    return {"modules": modules_scanned, "wrapped": callables_wrapped}


# ---------------------------------------------------------------------------
# 4. Logger factory and diagnostics
# ---------------------------------------------------------------------------

# The package whose loggers each ``subsystem_levels`` entry sets the level of. One
# package may lie inside another, as ``tools`` lies inside ``mcp``.
SUBSYSTEM_MAP = {
    "parsing": "ivy_lsp.core.parsing",
    "indexer": "ivy_lsp.core.indexer",
    "compilation": "ivy_lsp.core.compilation",
    "semantic": "ivy_lsp.core.semantic",
    "features": "ivy_lsp.lsp",
    "tools": "ivy_lsp.mcp.tools",
    "mcp": "ivy_lsp.mcp",
    "analysis": "ivy_lsp.core.analysis",
    "rfc": "ivy_lsp.core.rfc",
    "adapters": "ivy_lsp.core.adapters",
}


def apply_subsystem_levels() -> None:
    """Set each level of the ``subsystem_levels`` setting on its package's logger.

    A server calls this once, when its configuration is loaded; the ``index`` and
    ``detect`` commands do not. The package's module loggers have no level of
    their own, so they take the nearest one above them: a subsystem's level wins
    over the ``ivy_lsp`` logger's and the root's, whichever was set first, and
    ``tools`` wins over ``mcp`` for the tools. A subsystem with no entry keeps
    the level it had.

    A level decides which records are made, not where they are written. Each
    handler still applies its own level, so a DEBUG record of a DEBUG subsystem
    is not written by a handler that stands at WARNING.

    An entry whose subsystem or level is unknown is skipped with a WARNING. An
    entry of the environment variable that lacks its ``=`` or its subsystem is
    dropped before this function sees it, with none.

    The setting is read in this process only; a worker process that does not
    call this keeps its own levels.
    """
    from ivy_lsp.infra.config import get_config

    levels = logging.getLevelNamesMapping()
    for subsystem, level_name in get_config().subsystem_levels.items():
        package = SUBSYSTEM_MAP.get(subsystem)
        level = levels.get(level_name.upper())
        if package is None or level is None:
            logging.getLogger(__name__).warning(
                "subsystem_levels entry %s=%s ignored; the subsystems are %s and "
                "the levels %s",
                subsystem,
                level_name,
                ", ".join(SUBSYSTEM_MAP),
                ", ".join(levels),
            )
            continue
        logging.getLogger(package).setLevel(level)


def get_logger(name: str) -> logging.Logger:
    """Return the logger called *name*, as ``logging.getLogger`` does.

    It sets no level and adds no handler: :func:`apply_subsystem_levels` sets
    the levels, and the record reaches the root logger's handlers.

    Args:
        name: The logger's name, a module's ``__name__``.

    Returns:
        The logger.
    """
    return logging.getLogger(name)


def describe_logging_config() -> dict[str, Any]:
    """Return a summary of all active logging configuration for diagnostics."""
    from ivy_lsp.infra.config import get_config
    from ivy_lsp.infra.observability.session import (
        get_session_id_with_source,
        resolve_session_log_dir,
    )

    cfg = get_config()
    session_id, session_id_source = get_session_id_with_source()
    return {
        "log_level": cfg.log_level,
        "activity_level": cfg.activity_level,
        "subsystem_levels": dict(cfg.subsystem_levels),
        "debug_log": cfg.debug_log,
        "debug_log_path": cfg.debug_log_path,
        "observability_enabled": cfg.observability_enabled,
        "observability_dir": cfg.observability_dir,
        "observability_log_level": cfg.observability_log_level,
        "trace_all_functions": cfg.trace_all_functions,
        "handlers": [type(h).__name__ for h in logging.getLogger().handlers],
        "session_id": session_id,
        "session_id_source": session_id_source,
        # None for an unresolved session: it names no directory (ticket 11, ruling 4).
        "session_log_dir": (
            None if session_id is None else str(resolve_session_log_dir(session_id))
        ),
    }
