"""MCP server for ivy-lsp.

Exposes Ivy verification tools, structured diagnostics, include graph,
and fast lint as MCP tools via the Model Context Protocol. Shares the
same parsing and indexing code as the LSP server.

Usage:
    python -m ivy_lsp --mcp      # Standalone MCP over stdio
    python -m ivy_lsp             # LSP + MCP HTTP sidecar (default)
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

from ivy_lsp.core.parsing.parser_session import ivy_build_gate

# Re-export so that tests patching ``ivy_lsp.mcp.server.shared_ivy_check``
# continue to work after tool handlers moved to ``ivy_lsp.mcp.tools.*``.
from ivy_lsp.core.verification import run_ivy_check as shared_ivy_check  # noqa: F401
from ivy_lsp.infra.config import get_config
from ivy_lsp.infra.observability.core import ContextCopyingExecutor
from ivy_lsp.infra.observability.session import (
    CLAUDE_CONFIRMED,
    claude_process_state,
    workspace_hash,
)
from ivy_lsp.infra.utils.basename_cache import BasenameCache
from ivy_lsp.infra.utils.lazy_builder import LazyAsyncBuilder
from ivy_lsp.mcp import client as sidecar_client
from ivy_lsp.mcp.context import ToolContext
from ivy_lsp.mcp.model_builder import (
    build_mcp_model,
    build_requirement_graph,
    write_protocol_models,
)

logger = logging.getLogger(__name__)

# Note: Symbol/type extraction regex patterns formerly defined here have been
# relocated to ivy_lsp.core.parsing.tiered_extractor (Tier 3 fallback).  The
# _build_model() function now uses TieredExtractor for parser -> lexer -> regex
# cascade.  Include extraction is also handled by TieredExtractor.


from ivy_lsp.infra.utils.ivy_output import DEFAULT_EXCLUDE_DIRS
from ivy_lsp.infra.utils.ivy_output import find_ivy_files as _find_ivy_files_raw

# --- Visualization proxy dataclasses (module-level) ---


@dataclass
class _IndexerProxy:
    requirement_graph: Any


@dataclass
class _ServerProxy:
    indexer: _IndexerProxy
    initializing: bool = False
    workspace_root: str = ""  # H3: for relative path output


def _keep_host_answer(port: int, health: dict) -> None:
    """Keep what a qualifying host's ``/health`` says about it with its port.

    The session id it logs under, for a delegated call's rows; the
    selection it holds, which a call is compared against before it is sent;
    and the engine code it runs
    (:func:`~ivy_lsp.mcp.client.set_sidecar_host_engine`), which ``ivy_status``
    compares with this server's own.
    """
    sidecar_client.set_sidecar_host_session(port, health.get("session_id"))
    sidecar_client.set_sidecar_host_selection(port, health.get("selection"))
    sidecar_client.set_sidecar_host_engine(port, health)


#: Why the port a session slot names is not held, as a slot-answered call's
#: warning says it (:func:`~ivy_lsp.mcp.client.slot_answer_warning`).
_OWN_NOT_ADOPTED = "is not adopted yet"
_OWN_GONE = "gone: its /health gave no answer"
_OWN_WRONG = "it answered for another workspace or process"


def _own_failed(why: str) -> str:
    """The own-host reason for a port that failed its last check."""
    return f"failed its last check ({why})"


def _busy_bound() -> float:
    """How long a held busy host is kept: the longest runner deadline plus the margin.

    Read from the config at each poll, so it follows ``tool_timeout_scale``:
    a host is never dropped while one of its calls can still be running.
    """
    cfg = get_config()
    return max(cfg.effective_tool_timeouts().values(), default=0.0) + float(
        cfg.delegation_margin
    )


def _keep_busy(route: tuple[int, str], now: float, bound: float) -> bool:
    """Whether a held host whose ``/health`` timed out is still kept.

    The first timeout of a run starts its clock
    (:func:`~ivy_lsp.mcp.client.set_held_busy_since`); the host is kept until
    it has been busy for longer than *bound*, then dropped as gone.

    Args:
        route: The held route whose host timed out.
        now: This poll's ``time.monotonic()`` value.
        bound: Seconds a busy host is kept (:func:`_busy_bound`).

    Returns:
        True to keep holding *route*.
    """
    port, rule = route
    since = sidecar_client.held_busy_since(port)
    if since is None:
        sidecar_client.set_held_busy_since(port, now)
        logger.info(
            "[SIDECAR-MONITOR] Keeping port %d by rule %s: its /health timed out "
            "(busy host; dropped after %g s busy)",
            port,
            rule,
            bound,
        )
        return True
    if now - since <= bound:
        return True
    logger.info(
        "[SIDECAR-MONITOR] Dropping port %d by rule %s: busy for %.0f s, past %g s "
        "(gone host)",
        port,
        rule,
        now - since,
        bound,
    )
    sidecar_client.set_held_busy_since(None)
    return False


def _note_own_host(port: int, verdict: str, *, was_held: bool) -> None:
    """Record why the session slot's *port* is not held after this poll's check.

    A port that answered for another workspace or process failed its check.
    One that gave no answer failed it when it was held, or had already failed;
    otherwise it is not adopted yet (a host still starting). A timeout on a
    port not held changes no reason it already has.

    Args:
        port: The port the session slot names.
        verdict: :func:`~ivy_lsp.mcp.client.check_sidecar_host`'s verdict,
            not ``qualifies``.
        was_held: Whether *port* was held by rule own before this poll.
    """
    prior = sidecar_client.own_host_status()
    prior_reason = prior[1] if prior is not None and prior[0] == port else None
    # A reason other than "not adopted yet" is a check this port has failed.
    failed = None if prior_reason == _OWN_NOT_ADOPTED else prior_reason
    if verdict == sidecar_client.HOST_WRONG:
        reason = _own_failed(_OWN_WRONG)
    elif verdict == sidecar_client.HOST_GONE:
        reason = (
            _own_failed(_OWN_GONE)
            if was_held or failed is not None
            else _OWN_NOT_ADOPTED
        )
    else:
        reason = failed if failed is not None else _OWN_NOT_ADOPTED
    sidecar_client.set_own_host_status((port, reason))


async def _qualifying_route(
    ws_hash: str,
    workspace_root: str,
    owner_pid: int | None,
    held: tuple[int, str] | None,
    *,
    now: float | None = None,
    busy_bound: float | None = None,
    recheck_held_slot: bool = True,
) -> tuple[int, str] | None:
    """The sidecar this delegator may hold right now: own first, then the slot.

    Own: the session slot of *owner_pid* names a port whose ``/health``
    answers with this workspace root and that owner. A Language Server sees
    only its own session's saves, so a session's tools belong on its own
    server whenever it has one. Slot: the workspace slot's port, when its
    ``/health`` answers with this workspace root.

    A busy host is not a gone one. When the held route's ``/health`` times
    out, its port is there and its loop is running a call, so the route is
    kept until the host has been busy for longer than *busy_bound*. A busy
    host that is not held is not adopted. A host that refuses the connection,
    or answers for another workspace or process, is dropped at that poll.

    The session id the qualifying host's ``/health`` names is recorded with
    its port (:func:`~ivy_lsp.mcp.client.set_sidecar_host_session`), so a
    delegated call's rows name the host's Session folder at no extra request;
    so is the selection it states
    (:func:`~ivy_lsp.mcp.client.set_sidecar_host_selection`), which a call is
    compared against before it is sent. A host kept busy keeps the answer it
    last gave. Why the session slot's port is not held is recorded too
    (:func:`~ivy_lsp.mcp.client.set_own_host_status`), for the warning a call
    answered elsewhere carries.

    Args:
        ws_hash: The workspace hash both slots are keyed on.
        workspace_root: This delegator's workspace root.
        owner_pid: This process's parent once it is a confirmed Claude Code
            process; ``None`` reads no session slot.
        held: The route held now. A candidate equal to it is re-validated
            without its adoption warnings.
        now: This poll's ``time.monotonic()`` value; read when omitted.
        busy_bound: Seconds a held busy host is kept; :func:`_busy_bound`
            when omitted.
        recheck_held_slot: False keeps a held workspace-slot route without
            reading its host again when the own host does not qualify; the
            monitor re-reads it once its held interval has passed.

    Returns:
        ``(port, rule)``, or ``None`` when no sidecar qualifies.
    """
    now = time.monotonic() if now is None else now
    bound = _busy_bound() if busy_bound is None else busy_bound
    own_port = None
    own_busy = False
    if owner_pid is not None:
        own_port = sidecar_client.read_session_slot(ws_hash, owner_pid)
    if own_port is None:
        sidecar_client.set_own_host_status(None)
    else:
        route = (own_port, sidecar_client.ROUTE_OWN)
        check = await sidecar_client.check_sidecar_host(
            own_port, workspace_root, owner_pid, quiet=route == held
        )
        if check.verdict == sidecar_client.HOST_QUALIFIES:
            _keep_host_answer(own_port, check.health or {})
            sidecar_client.set_held_busy_since(None)
            sidecar_client.set_own_host_status((own_port, None))
            return route
        own_busy = check.verdict == sidecar_client.HOST_BUSY
        if own_busy and route == held:
            if _keep_busy(route, now, bound):
                sidecar_client.set_own_host_status((own_port, None))
                return route
            sidecar_client.set_own_host_status(
                (own_port, _own_failed(f"busy past {bound:g} s"))
            )
        else:
            _note_own_host(own_port, check.verdict, was_held=route == held)
    if (
        not recheck_held_slot
        and held is not None
        and held[1] == sidecar_client.ROUTE_SLOT
    ):
        return held
    port = sidecar_client.read_port_file(ws_hash=ws_hash)
    # The workspace slot can name the port whose /health just timed out; one
    # wait on it per poll is enough.
    if port is not None and not (own_busy and port == own_port):
        route = (port, sidecar_client.ROUTE_SLOT)
        check = await sidecar_client.check_sidecar_host(
            port, workspace_root, quiet=route == held
        )
        if check.verdict == sidecar_client.HOST_QUALIFIES:
            _keep_host_answer(port, check.health or {})
            sidecar_client.set_held_busy_since(None)
            return route
        if (
            check.verdict == sidecar_client.HOST_BUSY
            and route == held
            and _keep_busy(route, now, bound)
        ):
            return route
        logger.debug(
            "[SIDECAR-MONITOR] Workspace slot's port %d does not qualify (%s)",
            port,
            check.verdict,
        )
    sidecar_client.set_held_busy_since(None)
    return None


def _next_poll_interval(
    route: tuple[int, str] | None,
    *,
    elapsed: float,
    base: float,
    held: float,
    own_waiting: bool = False,
) -> float:
    """How long the monitor sleeps before its next poll.

    Args:
        route: The route held after this poll.
        elapsed: Seconds the monitor has slept so far.
        base: The first minute's interval while no port is held, and the
            interval while *own_waiting*.
        held: The interval while a port is held.
        own_waiting: Whether the session is away from its own host: this
            process's parent is a confirmed Claude Code process and the route
            held is not its own, so each poll reads the session slot.

    Returns:
        *base* while the session is away from its own host; else *held* while
        a port is held; else *base* for the first minute and at least 10 s
        after it.
    """
    if own_waiting:
        return base
    if route is not None:
        return held
    return base if elapsed <= 60 else max(base, 10.0)


def _describe_route(route: tuple[int, str] | None) -> str:
    """A held route in words, for the monitor's lines."""
    return "no port" if route is None else f"port {route[0]} by rule {route[1]}"


async def _sidecar_monitor(
    workspace_root: str,
    _poll_interval: float = 2.0,
    _max_iterations: int = 0,
    _held_interval: float = 30.0,
    _clock: Callable[[], float] = time.monotonic,
) -> None:
    """Background task: hold the sidecar this delegator's calls go to.

    At every poll the monitor holds the route :func:`_qualifying_route`
    gives, so an own Language Server is adopted as soon as it qualifies, a
    peer taking the workspace slot does not re-point a delegator that has its
    own, a held host that is busy is kept up to the busy bound, and one that
    refuses the connection or answers wrongly is dropped at that poll.

    While its parent is a confirmed Claude Code process and it does not hold
    its own host, it polls every *_poll_interval* (2 s), reading the session
    slot each time, so the session takes its own host within one interval of
    its qualifying, whether its slot was written before or after a
    workspace-slot host was held; that held host is read again only once
    *_held_interval* has passed since its last read.

    Args:
        workspace_root: Our workspace root for validation.
        _poll_interval: Override for testing (default 2s).
        _max_iterations: If >0, exit after N iterations (for testing).
        _held_interval: Override for testing (default 30s).
        _clock: The clock each poll reads once (default ``time.monotonic``).
    """
    if get_config().mcp_disable_upgrade:
        logger.info("[SIDECAR-MONITOR] Upgrade disabled by mcp_disable_upgrade")
        return

    ws_hash = workspace_hash(workspace_root)
    parent = os.getppid()
    # This process's parent, once Claude Code's record confirms it. The record
    # can be written after this server starts, so the question is asked at
    # each poll until the answer is yes; the parent cannot change without
    # this process ending, so a yes is kept.
    owner_pid: int | None = None
    logger.info(
        "[SIDECAR-MONITOR] Polling the session slot %s (read once parent process "
        "%d is a confirmed Claude Code process) and the workspace slot %s",
        sidecar_client.session_slot_path(ws_hash, parent),
        parent,
        sidecar_client.port_file_path(ws_hash),
    )
    elapsed = 0.0
    poll = _poll_interval
    iteration = 0
    # The busy clock and the own-host status describe this monitor's polls.
    sidecar_client.set_held_busy_since(None)
    sidecar_client.set_own_host_status(None)
    slot_read_at: float | None = None

    while True:
        await asyncio.sleep(poll)
        elapsed += poll
        iteration += 1

        if _max_iterations > 0 and iteration >= _max_iterations:
            return

        if owner_pid is None:
            state = await asyncio.to_thread(claude_process_state, parent)
            if state == CLAUDE_CONFIRMED:
                owner_pid = parent

        now = _clock()
        held = sidecar_client.get_sidecar_route()
        recheck = not (
            held is not None
            and held[1] == sidecar_client.ROUTE_SLOT
            and slot_read_at is not None
            and now - slot_read_at < _held_interval
        )
        route = await _qualifying_route(
            ws_hash, workspace_root, owner_pid, held, now=now, recheck_held_slot=recheck
        )
        if (
            route is not None
            and route[1] == sidecar_client.ROUTE_SLOT
            and (recheck or route != held)
        ):
            slot_read_at = now
        if route != held:
            # Only the port and its rule are stored — the connection is made
            # in safe_tool's event loop, per call, to avoid cross-event-loop
            # ClientSession issues.
            sidecar_client.set_sidecar_route(route)
            if route is None:
                logger.info(
                    "[SIDECAR-MONITOR] Holding no port, rule none (was: %s)",
                    _describe_route(held),
                )
            else:
                logger.info(
                    "[SIDECAR-MONITOR] Holding %s (was: %s)",
                    _describe_route(route),
                    _describe_route(held),
                )
        # Away from its own host: the session slot is read at every poll, so
        # one written while another host is held is seen within an interval.
        own_waiting = owner_pid is not None and (
            route is None or route[1] != sidecar_client.ROUTE_OWN
        )
        poll = _next_poll_interval(
            route,
            elapsed=elapsed,
            base=_poll_interval,
            held=_held_interval,
            own_waiting=own_waiting,
        )


_MCP_INSTRUCTIONS = (
    "Ivy Language Server MCP tools for formal verification. "
    "Tools: ivy_verify (check), ivy_compile (ivyc), ivy_model_info (show), "
    "ivy_diagnostics (mode: structural|full|collisions|dashboard), "
    "ivy_analysis (mode: includes|scope), "
    "ivy_status (mode: capabilities|health), "
    "ivy_assumptions (mode: list|audit), "
    "ivy_index (build/check the offline .ivy-index/); "
    "ivy_coverage (mode: matrix|stats|gaps|diff), "
    "ivy_extract_requirements (mode: structured|manifest), ivy_manifest, "
    "ivy_readback (mode: prepare|record|report); "
    "ivy_visualize (mode: dependencies|state_machine|layers|summary|requirements), "
    "ivy_patterns (mode: analyze|validate|compare|check|scaffold); "
    "ivy_quality (mode: suggestions|gate); "
    "ivy_propagation (mode: variants|serdes|impact); "
    "ivy_rfc (mode: get|search|section); "
    "ivy_workspace (action: set|get|list|clear), "
    "ivy_workflow_state (action: set|get|clear|get_build|set_build|"
    "append_journal|get_journal|record|standing|dossier), "
    "ivy_iut_test (run a test against an implementation under test)."
)


# ---------------------------------------------------------------------------
# StoredIndexLoad — the state of the process's stored-index load
# ---------------------------------------------------------------------------


class StoredIndexLoad:
    """The state of this process's load of its stored indexes, shared across threads.

    One of four states: ``not_started`` (no load was asked for: a state built
    without ``prewarm()``), ``loading`` (since a monotonic time), ``loaded``, or
    ``failed`` (with the error text). ``ended`` is set when a load ends, loaded
    or failed. Builds wait on it while it reads loading; readers take a
    ``snapshot()``.

    While it reads loading, the record can owe a reload: an index build that
    finished during the load asks for the stored indexes to be read again
    before the load ends. The guard is a leaf lock: nothing else is acquired,
    and nothing waits, while it is held.
    """

    NOT_STARTED = "not_started"
    LOADING = "loading"
    LOADED = "loaded"
    FAILED = "failed"

    def __init__(self) -> None:
        """Start in the not-started state."""
        self._guard = threading.Lock()
        self._state = self.NOT_STARTED
        self._loading_since: float | None = None
        self._failure: str | None = None
        self._reload_owed = False
        self.ended = threading.Event()

    def mark_loading(self) -> None:
        """Record that a load has started now."""
        with self._guard:
            self._state = self.LOADING
            self._loading_since = time.monotonic()
            self._failure = None
            self._reload_owed = False
            self.ended.clear()

    def mark_loaded(self) -> None:
        """Record that the load ended with the stored indexes loaded."""
        # Its caller, start_mcp's synchronous load, serves no tool during the load,
        # so no reload can be owed: the pre-warm ends with
        # mark_loaded_unless_reload_owed instead.
        with self._guard:
            self._end_holding_guard(self.LOADED, None)

    def _end_holding_guard(self, state: str, failure: str | None) -> None:
        # The end of a load, loaded or failed; the caller holds the guard.
        self._state = state
        self._failure = failure
        self._reload_owed = False
        self.ended.set()

    def owe_reload(self) -> bool:
        """Owe one more read of the stored indexes before the load ends.

        Returns:
            ``True`` when the record reads loading and now owes a reload;
            ``False`` when no load is in progress, and nothing was owed.
        """
        with self._guard:
            if self._state != self.LOADING:
                return False
            self._reload_owed = True
            return True

    def mark_loaded_unless_reload_owed(self, publish: Callable[[], None]) -> bool:
        """End the load loaded, unless a reload is owed.

        Atomic with ``owe_reload``: a reload owed before this step is seen
        here, and one asked for after it is refused, so none is lost.

        Args:
            publish: Hands the loaded context to its holders. It runs under
                the record's lock, just before the state reads loaded, so it
                must only assign: never take a lock, never wait.

        Returns:
            ``True`` when the load ended loaded (``publish`` ran); ``False``
            when a reload was owed: the owed mark is cleared, ``publish`` did
            not run, and the record still reads loading.
        """
        with self._guard:
            if self._reload_owed:
                self._reload_owed = False
                return False
            publish()
            self._end_holding_guard(self.LOADED, None)
            return True

    def mark_failed(self, error: str) -> None:
        """Record that the load ended in a failure, whether or not a reload is owed.

        Args:
            error: The failure's text, ``f"{type(exc).__name__}: {exc}"`` for
                an exception.
        """
        with self._guard:
            self._end_holding_guard(self.FAILED, error)

    def mark_failed_unless_reload_owed(self, error: str) -> bool:
        """End the load failed, unless a reload is owed.

        A load that read while an index build rewrote the files can fail on a
        half-written index; the owed reload is the read that can succeed.
        Atomic with ``owe_reload``, as ``mark_loaded_unless_reload_owed`` is.

        Args:
            error: The failure's text, ``f"{type(exc).__name__}: {exc}"`` for
                an exception.

        Returns:
            ``True`` when the load ended failed; ``False`` when a reload was
            owed: the owed mark is cleared and the record still reads loading.
        """
        with self._guard:
            if self._reload_owed:
                self._reload_owed = False
                return False
            self._end_holding_guard(self.FAILED, error)
            return True

    def is_loading(self) -> bool:
        """Return whether a load is in progress."""
        with self._guard:
            return self._state == self.LOADING

    def wait_until_not_loading(self) -> str:
        """Block, with no bound, while the record reads loading.

        Returns:
            The state the record read when the wait ended: ``not_started``,
            ``loaded`` or ``failed``, never ``loading``.
        """
        while True:
            with self._guard:
                if self._state != self.LOADING:
                    return self._state
            self.ended.wait()

    def snapshot(self) -> dict:
        """Return the record's state for readers.

        Returns:
            ``{"state": "not_started"}``, ``{"state": "loading", "seconds": s}``
            (seconds since the load started, one decimal), ``{"state":
            "loaded"}`` or ``{"state": "failed", "error": text}``.
        """
        with self._guard:
            if self._state == self.LOADING and self._loading_since is not None:
                return {
                    "state": self.LOADING,
                    "seconds": round(time.monotonic() - self._loading_since, 1),
                }
            if self._state == self.FAILED:
                return {"state": self.FAILED, "error": self._failure}
            return {"state": self._state}


# How long a tool call waits, polling on the event loop, for the stored-index load to
# end, or for a model or graph build it starts or finds running, during the load or
# after it; the build runs on past the answer. Read at call time, so a test may
# patch it.
STORED_INDEX_LOAD_WAIT_SECONDS = 5.0

# get_model_status()'s "waiting_for" value while the stored indexes load: a queued status
# carrying it waits for the stored-index load, not for another build's lock.
WAITING_FOR_STORED_INDEX_LOAD = "stored_index_load"


def reads_within_build_wait(status: dict) -> bool:
    """Whether a tool call reads a model or graph through the bounded two-step.

    A value that is ready or not built, a build queued behind the stored-index
    load, and a transient failure whose cooldown has passed are read through
    the two-step: it requests a build when none is queued or running, and waits
    for it at most ``STORED_INDEX_LOAD_WAIT_SECONDS``. A build already running
    or queued behind another build, and a failure inside its cooldown or a
    permanent one, are answered at once from the status: the call did not start
    that build, and no build would start for a failure.

    Args:
        status: A builder status, as ``get_model_status`` or
            ``get_req_graph_status`` returns it.

    Returns:
        True when the call reads through the two-step.
    """
    state = status.get("state")
    if state in ("ready", "not_built"):
        return True
    if state == "queued":
        return status.get("waiting_for") == WAITING_FOR_STORED_INDEX_LOAD
    return failure_past_its_cooldown(status)


def failure_past_its_cooldown(status: dict) -> bool:
    """Whether *status* is a transient build failure whose cooldown has passed.

    Such a failure reads ``failed`` until a build starts again, which only a
    read that requests one does; ``retry_in_seconds`` is rounded up, so 0 means
    the cooldown has passed.

    Args:
        status: A builder status, as ``get_model_status`` or
            ``get_req_graph_status`` returns it.

    Returns:
        True for a failure that is not permanent and has no cooldown left.
    """
    return (
        status.get("state") == "failed"
        and not status.get("permanent")
        and status.get("retry_in_seconds") == 0
    )


# ---------------------------------------------------------------------------
# McpServerState — replaces the nonlocal closures formerly in start_mcp()
# ---------------------------------------------------------------------------


class McpServerState:
    """Mutable state for the MCP server.

    Replaces the 15+ nonlocal closures in ``start_mcp()`` with a proper
    class whose methods reference ``self.*`` instead of closure-captured
    ``nonlocal`` variables.
    """

    def __init__(
        self,
        root: str,
        staging_dir: str | None = None,
        semantic_model: Any = None,
        requirement_graph: Any = None,
        resolver: Any = None,
        include_paths: list[str] | None = None,
        exclude_dirs: frozenset[str] = frozenset(),
        compiler_manager: Any = None,
    ):
        """Initialise server state from the same arguments ``start_mcp()`` receives."""
        # Workspace root
        self.root = root
        self.staging_dir = staging_dir
        # This process's subprocess compiler manager, or None.
        self.compiler_manager = compiler_manager

        # Config-driven timeouts/cooldowns
        _cfg = get_config()
        self._MODEL_RETRY_COOLDOWN = _cfg.model_retry_cooldown
        self._MODEL_BUILD_TIMEOUT = _cfg.model_build_timeout
        self._REQ_GRAPH_COOLDOWN = _cfg.req_graph_cooldown

        # Lazy SemanticModel (via LazyAsyncBuilder)
        # The builder owns the build thread; the timeout is a reporting deadline. The token
        # strings are literals HERE because the plugin's TestReadinessTokensMatchTheEngine
        # requires them verbatim in this file. ``lambda`` keeps ``self._build_model`` late-bound.
        # Both builders queue on the process-wide build lock (``gate``), so one build runs at a
        # time; a build's deadline clock and generation start when it gets the lock (32 r3, 68).
        self._model_builder: LazyAsyncBuilder[Any] = LazyAsyncBuilder(
            lambda: self._build_model(),
            timeout=self._MODEL_BUILD_TIMEOUT,
            retry_cooldown=self._MODEL_RETRY_COOLDOWN,
            name="semantic_model",
            subject="SemanticModel",
            deadline_token="[INDEX-MODEL-DEADLINE]",
            late_token="[INDEX-MODEL-LATE]",
            ready_token="[INDEX-MODEL-READY]",
            failed_token="[INDEX-MODEL-FAILED]",
            on_disk=True,
            log=logger,
            gate=ivy_build_gate,
            holder="semantic_model",
        )
        if semantic_model is not None:
            self._model_builder.value = semantic_model

        # Lazy RequirementGraph (via LazyAsyncBuilder)
        self._graph_builder: LazyAsyncBuilder[Any] = LazyAsyncBuilder(
            lambda: self._build_requirement_graph(),
            timeout=self._MODEL_BUILD_TIMEOUT,
            retry_cooldown=self._REQ_GRAPH_COOLDOWN,
            permanent_failure_check=lambda exc: isinstance(exc, ImportError),
            name="requirement_graph",
            subject="RequirementGraph",
            deadline_token="[INDEX-GRAPH-DEADLINE]",
            late_token="[INDEX-GRAPH-LATE]",
            ready_token="[INDEX-GRAPH-READY]",
            failed_token="[INDEX-GRAPH-FAILED]",
            log=logger,
            gate=ivy_build_gate,
            holder="requirement_graph",
        )
        if requirement_graph is not None:
            self._graph_builder.value = requirement_graph

        # File caches
        self._cached_ivy_files: list[str] | None = None
        self._cached_ivy_files_lock = threading.Lock()
        self._basename_cache_obj = BasenameCache(self.find_ivy_files_cached, root)

        # Dedicated thread pool for MCP tool handlers — isolates tool
        # execution from the builders' own threads (LazyAsyncBuilder starts one
        # per build), preventing starvation during heavy background compilation.
        # Each job runs in its tool call's context, so the call id and its
        # waits reach the thread (ivy-lsp-performance 04, R6).
        self._tool_executor = ContextCopyingExecutor(
            max_workers=get_config().tool_pool_size,
            thread_name_prefix="ivy-tool",
        )

        # Include resolution
        self._resolver = resolver
        self._include_paths = include_paths or []
        self._effective_exclude_dirs = DEFAULT_EXCLUDE_DIRS | exclude_dirs
        # Configured excludes only (DEFAULT_EXCLUDE_DIRS are basenames the walk
        # already prunes); trailing separators stripped, as the resolver does.
        self._exclude_paths = tuple(sorted(p.rstrip(os.sep) for p in exclude_dirs))

        # Stdlib modules — populated after construction via discover_stdlib_modules()
        self.discovered_stdlib: frozenset[str] = frozenset()

        # Workspace context — set after build_tool_context() by start_mcp()
        self.workspace_context: Any = None
        # The load that sets it: prewarm() and start_mcp's synchronous path record it,
        # and the model and graph builds wait while it reads loading.
        self.stored_index_load = StoredIndexLoad()

    # --- File finding ---

    def find_ivy_files(
        self, search_root: str, extra_paths: list[str] | None = None
    ) -> list[str]:
        """Find .ivy files respecting workspace include/exclude paths.

        When include_paths is set, walks only those subdirectories instead
        of scanning the entire workspace tree and post-filtering.

        Args:
            search_root: Root directory to search from.
            extra_paths: Additional relative paths to include in the scan
                regardless of workspace include_paths settings.
        """
        if self._include_paths or extra_paths:
            all_paths = list(self._include_paths) if self._include_paths else []
            if extra_paths:
                all_paths.extend(p for p in extra_paths if p not in all_paths)
            if all_paths:
                results: list[str] = []
                for ip in all_paths:
                    sub = os.path.join(search_root, ip)
                    if os.path.isdir(sub):
                        for rel in _find_ivy_files_raw(
                            sub, self._effective_exclude_dirs
                        ):
                            results.append(os.path.join(ip, rel))
                if not results and self._include_paths:
                    logger.warning(
                        "include_paths %s yielded no .ivy files under %s",
                        self._include_paths,
                        search_root,
                    )
                return sorted(set(results))
        return _find_ivy_files_raw(search_root, self._effective_exclude_dirs)

    def find_ivy_files_cached(self, search_root: str) -> list[str]:
        """Return cached file list, building on first call."""
        if self._cached_ivy_files is not None:
            return self._cached_ivy_files
        with self._cached_ivy_files_lock:
            if self._cached_ivy_files is not None:
                return self._cached_ivy_files
            self._cached_ivy_files = self.find_ivy_files(search_root)
            return self._cached_ivy_files

    # --- Basename cache ---

    def get_basename_cache(self) -> dict[str, list[str]]:
        """Build (or return cached) basename->[relative_paths] map for all .ivy files."""
        return self._basename_cache_obj.get()

    def make_resolve_callback(self):
        """Return the include resolver's own ``resolve``, or ``None``.

        There is one include chain: ``IncludeResolver.resolve``, which routes
        through the layer partitions and refuses cross-protocol fallback. This
        callback is that method, bound to the resolver, so lint and the model
        builders cannot answer an include differently. It is ``None`` when the
        resolver's startup init failed; callers skip the include check and
        report it INCOMPLETE (``resolver_unavailable``) rather than guess.

        Returns:
            ``self._resolver.resolve`` (``Callable[[str, str], str | None]``),
            or ``None`` when this state has no resolver.
        """
        return self._resolver.resolve if self._resolver is not None else None

    # --- Lazy SemanticModel (delegated to LazyAsyncBuilder) ---

    @property
    def semantic_model(self) -> Any:
        """Return the cached SemanticModel, or ``None`` if not yet built."""
        return self._model_builder.value

    @semantic_model.setter
    def semantic_model(self, value: Any) -> None:
        """Set the cached SemanticModel directly (e.g. from constructor args)."""
        self._model_builder.value = value

    async def get_model(self) -> Any:
        """Return the semantic model, building one if needed.

        While the stored indexes load, a build queues behind the load, so this
        waits for the model only up to ``STORED_INDEX_LOAD_WAIT_SECONDS`` and
        answers ``None`` then (at once if the build ends without a model).

        Returns:
            The semantic model, or ``None`` when it is not ready.
        """
        if self.stored_index_load.is_loading():
            return await self._get_within_stored_index_load_wait(self._model_builder)
        return await self._model_builder.get()

    def get_model_status(self) -> dict:
        """Return the current model build status for error surfacing.

        While the stored indexes load and the model is not ready, the status
        reads ``queued``, waiting for the stored-index load.

        Returns:
            The builder's status, or ``{"state": "queued", "waiting_for":
            WAITING_FOR_STORED_INDEX_LOAD, "waited_s": s}`` (the load's seconds
            so far) during the load.
        """
        return self._status_during_the_load(self._model_builder)

    def get_req_graph_status(self) -> dict:
        """Return the requirement graph's build status, as ``get_model_status`` does.

        While the stored indexes load and the graph is not ready, the status
        reads ``queued``, waiting for the stored-index load. A graph build
        requested then waits for the load after taking the build lock, so its
        builder alone would read ``building``; the overlay keeps a call during
        the load one that requests the build and waits for it.

        Returns:
            The graph builder's status, or the load's ``queued`` status during
            the load.
        """
        return self._status_during_the_load(self._graph_builder)

    def _status_during_the_load(self, builder: LazyAsyncBuilder) -> dict:
        # A value that is not ready reads queued, waiting for the load, while it runs.
        status = builder.get_status()
        if status.get("state") == "ready":
            return status
        load = self.stored_index_load.snapshot()
        if load["state"] != StoredIndexLoad.LOADING:
            return status
        return {
            "state": "queued",
            "waiting_for": WAITING_FOR_STORED_INDEX_LOAD,
            "waited_s": load["seconds"],
        }

    @staticmethod
    async def _get_within_stored_index_load_wait(builder: LazyAsyncBuilder) -> Any:
        # Both calls poll on the event loop. The first requests a build if none is queued or
        # running (during the load, it queues behind the load) and returns at once; the
        # second waits on that build up to the bound and returns as soon as it ends,
        # with its value or None.
        value = await builder.get_or_wait(0)
        if value is not None:
            return value
        return await builder.get_or_wait(STORED_INDEX_LOAD_WAIT_SECONDS)

    async def get_model_or_none(self, timeout: float = 5.0) -> Any:
        """Return the model if ready, or wait briefly if building. Never blocks long."""
        return await self._model_builder.get_or_wait(timeout)

    async def get_req_graph_or_none(self, timeout: float = 5.0) -> Any:
        """Return the requirement graph, waiting at most *timeout* for a running build.

        On an idle builder this starts a build and returns ``None`` at once, as
        ``get_model_or_none`` does for the model.

        Args:
            timeout: Seconds to wait for a build already queued or running.

        Returns:
            The requirement graph, or ``None`` when it is not ready.
        """
        return await self._graph_builder.get_or_wait(timeout)

    def invalidate_caches(self) -> None:
        """Reset all cached models and file lists.

        Called after ivy_index rebuilds to force fresh model construction
        from the updated .ivy-index/ on the next tool access.
        """
        self._model_builder.invalidate()
        self._graph_builder.invalidate()
        self._drop_file_caches()

    def _drop_file_caches(self) -> None:
        # The file half of invalidate_caches: the .ivy file list and the basename map.
        self._cached_ivy_files = None
        if self._basename_cache_obj is not None:
            self._basename_cache_obj.invalidate()

    def follow_workspace_files(self) -> None:
        """Bring this process's workspace files to the disk, before a tool call.

        The resolver looks at the folders its last walk read and, only when
        one moved, reads the files again. A file added or removed then also
        drops the cached file walk and the basename map, so a whole-model or
        directory reading counts what the resolver lists. The model and the
        requirement graph are kept: this process builds them whole, and
        rebuilds them after an ``ivy_index``.
        """
        if self._resolver is None:
            return
        refresh = self._resolver.refresh_if_moved()
        if refresh is not None and (refresh.added or refresh.removed):
            self._drop_file_caches()

    def _write_protocol_models(self, models):
        # Runs on the model build's thread, from build_mcp_model's one write site. One generation
        # check per call, before the per-protocol loop. The window between this check and the
        # write is accepted: an invalidate() landing inside it still writes one stale model.
        if not self._model_builder.is_current_build():
            logger.warning(
                "SemanticModel build superseded by invalidate(); "
                "not written to .ivy-index"
            )
            return
        write_protocol_models(
            root=self.root,
            models=models,
            find_ivy_files_fn=self.find_ivy_files,
        )

    def _wait_for_stored_index_load(self, subject: str) -> None:
        # Runs on a build's thread, after it took the build lock; the load never takes that
        # lock, so the wait cannot deadlock. A record that reads not started does not wait.
        load = self.stored_index_load
        if not load.is_loading():
            return
        logger.info("[MCP-INDEX] %s build waits for the stored-index load", subject)
        started = time.monotonic()
        ended = load.wait_until_not_loading()
        logger.info(
            "[MCP-INDEX] %s build waited %.1f s for the stored-index load, which %s",
            subject,
            time.monotonic() - started,
            ended,
        )

    def _build_model(self):
        self._wait_for_stored_index_load("SemanticModel")
        return build_mcp_model(
            workspace_context=self.workspace_context,
            root=self.root,
            include_paths=self._include_paths,
            exclude_dirs=self._effective_exclude_dirs,
            resolver=self._resolver,
            find_ivy_files_fn=self.find_ivy_files_cached,
            stdlib_modules=self.discovered_stdlib,
            write_model_fn=self._write_protocol_models,
            stored_index_load_error=self.stored_index_load.snapshot().get("error"),
        )

    # --- Lazy RequirementGraph (delegated to LazyAsyncBuilder) ---

    async def get_req_graph(self) -> Any:
        """Return the requirement graph, lazily building one if needed.

        While the stored indexes load, this waits for the graph only up to
        ``STORED_INDEX_LOAD_WAIT_SECONDS``, as ``get_model`` does.

        Returns:
            The requirement graph, or ``None`` when it is not ready.
        """
        if self.stored_index_load.is_loading():
            return await self._get_within_stored_index_load_wait(self._graph_builder)
        return await self._graph_builder.get()

    def _populate_semantic_model_from_graph(self, graph: Any) -> None:
        """Mirror RequirementGraph nodes and edges into the SemanticModel.

        The RequirementGraph bridges domain-specific extraction data into the
        unified SemanticModel so that both models stay consistent.  This
        function only *adds* to the SemanticModel, never replaces it.

        If the SemanticModel has not been built yet, this is a no-op.  So is it
        for a graph build that ``invalidate()`` superseded: that landing is stored
        neither in memory nor on disk, so it must not feed the live model either.
        """
        if not self._graph_builder.is_current_build():
            logger.warning(
                "RequirementGraph build superseded by invalidate(); "
                "not merged into the SemanticModel"
            )
            return
        if self.semantic_model is None:
            logger.debug(
                "SemanticModel not yet built; skipping requirement "
                "graph bridge (data will be available via "
                "RequirementGraph only)"
            )
            return

        try:
            from ivy_lsp.core.analysis.requirement_graph import EdgeType
            from ivy_lsp.core.semantic.edges import SemanticEdgeType

            # Map RequirementGraph EdgeType -> SemanticEdgeType
            _edge_type_map = {
                EdgeType.READS: SemanticEdgeType.READS,
                EdgeType.WRITES: SemanticEdgeType.WRITES,
                EdgeType.CONSTRAINS: SemanticEdgeType.CONSTRAINS,
                EdgeType.DEPENDS_ON: SemanticEdgeType.DEPENDS_ON,
                EdgeType.PROPAGATED_FROM: SemanticEdgeType.PROPAGATED_FROM,
                EdgeType.COVERS: SemanticEdgeType.COVERS,
            }

            model = self.semantic_model

            # Add nodes: requirements, actions, state vars, properties
            for req in graph.requirements.values():
                model.add_node(req)
            for action in graph.actions.values():
                model.add_node(action)
            for sv in graph.state_vars.values():
                model.add_node(sv)
            for prop in graph.properties.values():
                model.add_node(prop)

            # Add edges, translating EdgeType -> SemanticEdgeType
            for src, etype, dst in graph.edges:
                sem_etype = _edge_type_map.get(etype)
                if sem_etype is not None:
                    model.add_edge(src, sem_etype, dst)
                else:
                    logger.debug(
                        "Unmapped edge type %s in requirement graph; skipping",
                        etype,
                    )

            logger.info(
                "Bridged requirement graph into SemanticModel: "
                "%d requirements, %d actions, %d state vars, %d edges",
                len(graph.requirements),
                len(graph.actions),
                len(graph.state_vars),
                len(graph.edges),
            )
        except Exception:
            logger.warning(
                "Failed to bridge requirement graph into SemanticModel",
                exc_info=True,
            )

    def _build_requirement_graph(self):
        self._wait_for_stored_index_load("RequirementGraph")
        return build_requirement_graph(
            root=self.root,
            ivy_files=self.find_ivy_files_cached(self.root),
            resolver=self._resolver,
            include_paths=self._include_paths,
            exclude_dirs=self._effective_exclude_dirs,
            enrichment_adapter=getattr(self, "_enrichment", None),
            workspace_context=self.workspace_context,
            find_ivy_files_cached_fn=self.find_ivy_files_cached,
            populate_semantic_model_fn=self._populate_semantic_model_from_graph,
        )

    # --- Visualization server proxy ---

    async def make_viz_server_proxy(self):
        """Create a minimal server-like object for visualization handlers.

        The visualization handlers in features/visualization.py expect a
        server object with ``server.indexer.requirement_graph``.  This
        requests the requirement graph's build on first use and returns a
        lightweight proxy that satisfies that contract.

        Like a tool's own graph read, it reads the graph's status first
        (:func:`reads_within_build_wait`): the call that starts the build, or
        finds it queued behind the stored-index load, waits for it at most
        ``STORED_INDEX_LOAD_WAIT_SECONDS``; a build already running or queued
        behind another build, or a failure inside its cooldown or for good,
        leaves the proxy's graph ``None`` at once. The build runs on, and the
        handlers answer a ``None`` graph as not ready.
        """
        graph = None
        if reads_within_build_wait(self.get_req_graph_status()):
            graph = await self._get_within_stored_index_load_wait(self._graph_builder)
        return _ServerProxy(
            indexer=_IndexerProxy(requirement_graph=graph),
            workspace_root=self.root,
        )

    # --- Pre-warming ---

    def prewarm(self, tool_context: ToolContext | None = None) -> None:
        """Load workspace context and pre-warm model/graph in background thread.

        The workspace context load is always deferred here (rather than running
        synchronously in start_mcp) so that the MCP stdio transport can begin
        accepting messages immediately.  Claude Code's MCP connection timeout
        is 30 s, but indexing 5+ protocols can take 50+ s.

        Args:
            tool_context: If provided, workspace_context will be set on both
                this McpServerState and the ToolContext once loading completes.
        """
        _cfg = get_config()
        _prewarm_model = _cfg.prewarm_model
        _prewarm_graph = _cfg.prewarm_graph

        def _prewarm_fn():
            import asyncio as _asyncio

            # The record reads loading until this thread ends it, and a build waits on it:
            # the finally ends it before Phase 2, whatever escapes before then.
            load = self.stored_index_load
            try:
                # A stage that was not requested says so first, before the workspace load:
                # the config has already decided it, and a reader of that stage's tokens
                # then reads "off" at once rather than "building" while the load and the
                # other stage run.
                if not _prewarm_model:
                    logger.info("[INDEX-MODEL-SKIPPED] Model pre-warm not requested")
                if not _prewarm_graph:
                    logger.info("[INDEX-GRAPH-SKIPPED] Graph pre-warm not requested")

                # --- Phase 1: load workspace context (must run before model/graph) ---
                def _publish() -> None:
                    # Runs under the record's lock as the load ends: assignments only.
                    self.workspace_context = ws_ctx
                    if tool_context is not None:
                        tool_context.workspace_context = ws_ctx
                        tool_context.workspace_context_error = None

                # An index build that finished during the load owes a reload: the stored
                # indexes are read again, the newer index on disk winning, while one is owed,
                # whether the read before it loaded or failed. Only the final context reaches
                # the holders, as the record ends.
                ws_ctx: Any = None
                protocols: list[str] | None = None
                loaded = False
                reloaded = False
                while True:
                    try:
                        from ivy_lsp.core.workspace.context import WorkspaceContext

                        ws_ctx = WorkspaceContext.load(self.root)
                        protocols = (
                            ws_ctx.list_protocols() if ws_ctx.has_index() else None
                        )
                        if reloaded:
                            # Every build waits for the load, so none has read a context yet:
                            # only the file caches go. Invalidating a builder would discard a
                            # build that took the build lock during the load and waits on it.
                            self._drop_file_caches()
                        # Handing the context to its holders is part of the load: a raise
                        # here ends the record failed with its error, and Phase 2 still runs.
                        if load.mark_loaded_unless_reload_owed(_publish):
                            loaded = True
                            break
                    except Exception as exc:
                        logger.warning(
                            "[MCP-INDEX] WorkspaceContext loading failed",
                            exc_info=True,
                        )
                        error = f"{type(exc).__name__}: {exc}"
                        if tool_context is not None:
                            tool_context.workspace_context_error = error
                        if load.mark_failed_unless_reload_owed(error):
                            break
                    reloaded = True
                    logger.info(
                        "[MCP-INDEX] An index build finished during the stored-index "
                        "load; loading the stored indexes again"
                    )
                # Only after the load ended loaded, and outside the load's except: nothing
                # here can turn a loaded record failed.
                if loaded:
                    if protocols is not None:
                        logger.info(
                            "[MCP-INDEX] Loaded offline index for: %s",
                            ", ".join(protocols),
                        )
                    else:
                        logger.info("[MCP-INDEX] No offline indexes found")
            finally:
                if load.is_loading():
                    load.mark_failed(
                        "the pre-warm thread stopped before the stored-index load ended"
                    )

            # --- Phase 2: pre-warm model and graph ---
            #
            # The bracketed tokens below are READINESS SENTINELS: panther-ivy-plugin's hooks
            # (mcp/indexing-ready.py, mcp/indexing-wait.py) poll this log for them to decide
            # whether a semantic model exists. One token asserts ONE outcome -- a token logged
            # on both success and failure cannot be read, and its consumers end up matching
            # message prose they do not own. Three levels:
            #   start   [INDEX-PREWARM]                     a stage/the thread is starting
            #   stage   [INDEX-{MODEL,GRAPH}-{READY,FAILED,DEADLINE,LATE,SKIPPED}]
            #           a reached stage ends in READY, in FAILED, or in DEADLINE followed later
            #           by LATE + READY or by FAILED. The builders log DEADLINE, LATE, FAILED
            #           and the READY of a late landing from their own threads. A stage that
            #           was not requested logs SKIPPED once, at the thread's start (above,
            #           before the workspace load), and nothing else.
            #   thread  [MCP-PREWARM-{SKIPPED,DONE,FAILED}]  exactly one per run; LATE and READY
            #           may follow it (a build's timeout is a reporting deadline, not a kill)
            # A stage is "past its deadline" ONLY when that build's DEADLINE was logged: a build
            # another caller started is waited on like one the pre-warm started.
            # Keep every token a string LITERAL ending in "]": consumers grep for them and
            # match by substring, so the bracket is what keeps one token from matching inside
            # another. Pinned by tests/test_mcp_prewarm_sentinels.py and by the plugin's
            # parity test.
            if not (_prewarm_model or _prewarm_graph):
                logger.info("[MCP-PREWARM-SKIPPED] Workspace loaded (prewarm disabled)")
                return

            loop = _asyncio.new_event_loop()
            stage = ""
            failed_stages: list[str] = []
            deadline_stages: list[str] = []

            def _stage_outcome(stage_name: str, value: Any, builder: Any) -> bool:
                """Classify a stage that returned; return True when it produced a value."""
                if value is None:
                    # get() answers None at once when a build another caller started is
                    # running. Wait on it as a starter would: until it lands or its DEADLINE
                    # is logged, so "building" below always means "past its deadline".
                    loop.run_until_complete(builder.wait_for_active())
                    value = builder.value
                if value is not None:
                    return True
                if builder.get_status().get("state") == "building":
                    # Past its reporting deadline: the build runs on and the builder logs
                    # LATE + READY (or FAILED) itself. Move on to the next stage.
                    deadline_stages.append(stage_name)
                else:
                    # The builder already logged FAILED.
                    failed_stages.append(stage_name)
                return False

            try:
                if _prewarm_model:
                    stage = "model"
                    logger.info("[INDEX-PREWARM] Starting model pre-warm...")
                    model = loop.run_until_complete(self.get_model())
                    if _stage_outcome("model", model, self._model_builder):
                        logger.info("[INDEX-MODEL-READY] SemanticModel pre-warmed")
                if _prewarm_graph:
                    stage = "graph"
                    logger.info("[INDEX-PREWARM] Starting graph pre-warm...")
                    graph = loop.run_until_complete(self.get_req_graph())
                    if _stage_outcome("graph", graph, self._graph_builder):
                        logger.info("[INDEX-GRAPH-READY] RequirementGraph pre-warmed")
            except Exception:
                # Attribute the raise to its stage first: without a stage-level token a
                # reader is left with only [INDEX-PREWARM] and takes it for "still building".
                if stage == "model":
                    logger.error("[INDEX-MODEL-FAILED] Model pre-warm raised")
                elif stage == "graph":
                    logger.error("[INDEX-GRAPH-FAILED] Graph pre-warm raised")
                logger.error(
                    "[MCP-PREWARM-FAILED] Pre-warming raised in the %s stage",
                    stage or "setup",
                    exc_info=True,
                )
            else:
                # DONE means every REQUESTED stage produced a value -- not merely that
                # nothing raised, which is also true after a stage returned None.
                if failed_stages or deadline_stages:
                    parts = [
                        (
                            f"{name} (still running past its reporting deadline)"
                            if name in deadline_stages
                            else name
                        )
                        for name in ("model", "graph")
                        if name in failed_stages or name in deadline_stages
                    ]
                    logger.warning(
                        "[MCP-PREWARM-FAILED] Pre-warming finished without: %s",
                        ", ".join(parts),
                    )
                else:
                    logger.info("[MCP-PREWARM-DONE] Background pre-warming complete")
            finally:
                loop.close()

        # Marked here, before the thread starts, so a tool call that races the thread's
        # start never reads "not started" and builds without waiting for the load.
        self.stored_index_load.mark_loading()
        _prewarm_thread = threading.Thread(
            target=_prewarm_fn, name="mcp-prewarm", daemon=True
        )
        _prewarm_thread.start()
        logger.info("[INDEX-PREWARM] Background workspace load + pre-warming started")

    # --- ToolContext construction ---

    def build_tool_context(self) -> ToolContext:
        """Build a ToolContext wired to this state's methods."""
        from ivy_lsp.core.indexer.include_resolver import discover_stdlib_modules

        self.discovered_stdlib = discover_stdlib_modules()

        ctx = ToolContext(
            root=self.root,
            staging_dir=self.staging_dir,
            stdlib_modules=self.discovered_stdlib,
        )
        # Wire up callables backed by this state's methods
        ctx.find_ivy_files = self.find_ivy_files_cached
        ctx.get_exclude_paths = lambda: self._exclude_paths
        ctx.get_model = self.get_model
        ctx.get_model_or_none = self.get_model_or_none
        ctx.get_model_status = self.get_model_status
        ctx.get_stored_index_load = self.stored_index_load.snapshot
        ctx.owe_stored_index_reload = self.stored_index_load.owe_reload
        ctx.get_req_graph_or_none = self.get_req_graph_or_none
        ctx.get_req_graph_status = self.get_req_graph_status
        ctx.make_viz_server_proxy = self.make_viz_server_proxy
        ctx.get_basename_cache = self.get_basename_cache
        ctx.make_resolve_callback = self.make_resolve_callback
        ctx.include_resolver = self._resolver
        ctx.tool_executor = self._tool_executor
        ctx.compiler_manager = self.compiler_manager
        ctx.invalidate_caches = self.invalidate_caches
        ctx.follow_workspace_files = self.follow_workspace_files

        # Wire up RFC service
        from ivy_lsp.core.rfc.service import RfcService
        from ivy_lsp.infra.config import get_config

        cfg = get_config()
        cache_dir = cfg.rfc_cache_dir
        if cache_dir is None and self.root:
            cache_dir = os.path.join(self.root, ".ivy-cache", "rfc")
        ctx.rfc_service = RfcService(
            cache_dir=cache_dir,
            cache_ttl=cfg.rfc_cache_ttl,
            local_dir=cfg.rfc_local_dir,
            offline=cfg.rfc_offline,
        )

        return ctx


def create_mcp_app(ctx: ToolContext) -> Any:
    """Create a FastMCP application with all Ivy tools registered.

    Pure tool registration — no startup logic. Used by both the standalone
    MCP stdio mode and the HTTP sidecar mode.

    Args:
        ctx: Shared ToolContext with workspace state and helpers.

    Returns:
        A configured FastMCP instance.
    """
    from mcp.server.fastmcp import FastMCP  # type: ignore[import-not-found]

    mcp = FastMCP("ivy-lsp", instructions=_MCP_INSTRUCTIONS)

    from ivy_lsp.mcp.tools import register_all_tools

    register_all_tools(mcp, ctx)
    return mcp
