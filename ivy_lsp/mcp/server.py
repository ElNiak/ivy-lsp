"""MCP server for ivy-lsp.

Exposes Ivy verification tools, structured diagnostics, include graph,
and fast lint as MCP tools via the Model Context Protocol. Shares the
same parsing and indexing code as the LSP server.

Usage:
    ivy_lsp --mcp      # Standalone MCP over stdio
    ivy_lsp            # LSP + MCP HTTP sidecar (default)
"""

from __future__ import annotations

import asyncio
import copy
import os
import threading
import time
from dataclasses import dataclass, replace
from typing import Any, Callable, Iterable

from ivy_lsp.core.parsing.parser_session import ivy_build_gate
from ivy_lsp.core.workspace.context import (
    ProtocolIndex,
    StalenessInfo,
    stored_index_path,
    vouched_files,
)
from ivy_lsp.core.workspace.detection import faulty_markers
from ivy_lsp.infra.config import get_config
from ivy_lsp.infra.observability import get_logger
from ivy_lsp.infra.observability.core import ContextCopyingExecutor
from ivy_lsp.infra.observability.session import (
    CLAUDE_CONFIRMED,
    claude_process_state,
    workspace_hash,
)
from ivy_lsp.infra.progress import progress
from ivy_lsp.infra.utils.basename_cache import BasenameCache
from ivy_lsp.infra.utils.folder_exclusion import excluded_in_one_form
from ivy_lsp.infra.utils.ivy_output import find_ivy_files as _find_ivy_files_raw
from ivy_lsp.infra.utils.lazy_builder import LazyAsyncBuilder
from ivy_lsp.infra.utils.linked_folders import named_by_place
from ivy_lsp.infra.utils.protocol_store import way_out
from ivy_lsp.mcp import client as sidecar_client
from ivy_lsp.mcp.context import BuildGenerations, ToolContext
from ivy_lsp.mcp.model_builder import (
    build_mcp_model,
    build_requirement_graph,
    stored_index_faults,
    write_protocol_models,
)

logger = get_logger(__name__)

# Note: Symbol/type extraction regex patterns formerly defined here have been
# relocated to ivy_lsp.core.parsing.tiered_extractor (Tier 3 fallback).  The
# _build_model() function now uses TieredExtractor for parser -> lexer -> regex
# cascade.  Include extraction is also handled by TieredExtractor.

# --- Visualization proxy dataclasses (module-level) ---


@dataclass
class _IndexerProxy:
    requirement_graph: Any


@dataclass
class _ServerProxy:
    indexer: _IndexerProxy
    initializing: bool = False
    workspace_root: str = ""  # H3: for relative path output
    exclude_paths: tuple[str, ...] = ()  # the folders no manifest is read from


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
    "ivy_status (mode: capabilities|health|progress), "
    "ivy_assumptions (mode: list|audit), "
    "ivy_index (build/check the offline .ivy-index/); "
    "ivy_coverage (mode: matrix|stats|gaps|diff), "
    "ivy_extract_requirements (mode: structured|manifest), ivy_manifest, "
    "ivy_readback (mode: prepare|record|answer|report); "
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

    One of five states: ``not_started`` (no load was asked for: a state built
    without ``prewarm()``), ``deferred`` (the start read every manifest, each
    stored index can vouch, and the load waits for the first call that needs
    it), ``loading`` (since a monotonic
    time), ``loaded``, or ``failed`` (with the error text). ``ended`` is set when
    a load ends, loaded or failed. Builds wait on it while it reads loading;
    readers take a ``snapshot()``.

    While it reads loading, the record can owe a reload: an index build that
    finished during the load asks for the stored indexes to be read again
    before the load ends. The guard is a leaf lock: nothing else is acquired,
    and nothing waits, while it is held.
    """

    NOT_STARTED = "not_started"
    DEFERRED = "deferred"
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

    def mark_deferred(self) -> None:
        """Record that the start checked the stored indexes and loaded none."""
        with self._guard:
            self._state = self.DEFERRED

    def mark_loading(self) -> None:
        """Record that a load has started now."""
        with self._guard:
            self._begin_holding_guard()

    def start_if_deferred(self) -> bool:
        """Record that a deferred load starts now, if the record reads deferred.

        Atomic: of several callers that find the record deferred, one alone
        turns it loading.

        Returns:
            True when the record read deferred and now reads loading.
        """
        with self._guard:
            if self._state != self.DEFERRED:
                return False
            self._begin_holding_guard()
            return True

    def _begin_holding_guard(self) -> None:
        # The start of a load; the caller holds the guard.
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
            ``{"state": "not_started"}``, ``{"state": "deferred"}``,
            ``{"state": "loading", "seconds": s}`` (seconds since the load
            started, one decimal), ``{"state": "loaded"}`` or ``{"state":
            "failed", "error": text}``.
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


# What ivy_status says of a stored-index load a start deferred.
DEFERRED_LOAD_TEXT = "not loaded yet: loads at the first call that needs it"

# How long a tool call waits, polling on the event loop, for the stored-index load to
# end, or for a model or graph build it starts or finds running, during the load or
# after it; the build runs on past the answer. Read at call time, so a test may
# patch it.
STORED_INDEX_LOAD_WAIT_SECONDS = 5.0

# get_model_status()'s "waiting_for" value while the stored indexes load: a queued
# status carrying it waits for the stored-index load, not for another build's lock.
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


def _manifest_stamps(root: str) -> dict[str, tuple[int, int, int]]:
    """Look at each protocol's manifest: one stat each, and nothing is read.

    Args:
        root: The workspace root.

    Returns:
        By protocol, what tells one manifest from the next that takes its place. A
        protocol without a manifest is left out.
    """
    from ivy_lsp.core.workspace.context import protocol_directories

    stamps = {}
    for folder in protocol_directories(root):
        try:
            found = os.stat(os.path.join(stored_index_path(folder), "manifest.json"))
        except OSError:
            continue
        protocol = os.path.basename(folder)
        stamps[protocol] = (found.st_mtime_ns, found.st_ino, found.st_size)
    return stamps


def _a_later_load_may_take(root: str, protocol: str) -> bool:
    """Say whether a protocol without a loaded index may have one all the same.

    Its manifest may have appeared since, may be gone while a build puts the next
    index in place, or may not have been readable just then. It has none when a link
    leads its index elsewhere, when its manifest is refused, as is the one that this
    process's own model build leaves for a protocol without an index
    (``write_protocol_models``), and when a load or a build finds no source of it.

    Args:
        root: The workspace root.
        protocol: The protocol's name.
    """
    from ivy_lsp.core.workspace.context import (
        build_finds_sources,
        read_manifest,
        scan_for_ivy_sources,
        stored_index_refusal,
    )

    folder = os.path.join(root, "protocol-testing", protocol)
    if way_out(stored_index_path(folder)) is not None:
        return False
    manifest = read_manifest(stored_index_path(folder))
    if manifest is not None and stored_index_refusal(manifest, protocol) is not None:
        return False
    return any(scan_for_ivy_sources(folder)) and build_finds_sources(folder, root)


@dataclass
class KeptIndex(ProtocolIndex):
    """An index in use that the last load went without, or could not compare.

    The look before a call loads the stored indexes again once that can change.
    """

    #: Whether a closed folder kept that load from every file that the protocol has in
    #: it (:func:`_sources_are_hidden`).
    hidden: bool = False


def _sources_are_hidden(index: ProtocolIndex) -> bool:
    """Say whether a closed folder is why no file of an index can be looked at.

    Nothing then says whether they changed. A file that is missing from a folder that
    can be entered is gone, and hides nothing.
    """
    protocol_dir = os.path.dirname(index.index_dir)
    hidden = False
    for name in index.manifest.get("files", {}):
        try:
            os.stat(os.path.join(protocol_dir, name))
        except PermissionError:
            hidden = True
        except (OSError, ValueError):  # ValueError: a name that no disk can hold
            continue
        else:
            return False
    return hidden


def _a_marker_is_hidden(workspace_root: str) -> bool:
    """Say whether a marker may not be read, so that what it excludes is unknown."""
    for marker in faulty_markers(workspace_root):
        try:
            open(os.path.join(workspace_root, marker)).close()
        except PermissionError:
            return True
        except OSError:
            continue
    return False


def _staleness_beside_hidden_files(
    before: StalenessInfo, now: StalenessInfo, index: ProtocolIndex, root: str
) -> StalenessInfo:
    """Take the staleness of an index whose own files a closed folder hides.

    *now* counts each hidden file as gone, so the one from *before* stands. Two things
    that are known without them outrank it: a file that the index was built from and
    that is not there, as a folder that can be entered says, and other excluded
    folders. Neither counts while the index's own protocol folder is closed, through
    which each file is looked up. Other excluded folders do not count either while any
    marker of the workspace *root* may not be read.

    Two changes do not count until the folder opens, though they can be seen: an edit
    of an included file of another protocol or of the library, and the end of what
    outranked, as when the missing file is back. *before* is then the raised one.
    """
    if now.reason is not None and not _a_marker_is_hidden(root):
        return now
    protocol_dir = os.path.dirname(index.index_dir)
    for name in vouched_files(index.manifest):
        try:
            os.stat(os.path.join(protocol_dir, name))
        except (FileNotFoundError, NotADirectoryError):
            return now
        except (OSError, ValueError):  # ValueError: a name that no disk can hold
            continue
    return before


def _a_missing_file_is_back(index: ProtocolIndex) -> bool:
    """Say whether a file that the load of an index did not find is there now."""
    protocol_dir = os.path.dirname(index.index_dir)
    return any(
        change.reason == "removed"
        and os.path.exists(os.path.join(protocol_dir, change.rel_path))
        for change in index.staleness.file_changes
    )


def _kept(index: ProtocolIndex, staleness: StalenessInfo, hidden: bool) -> KeptIndex:
    return KeptIndex(**vars(index) | {"staleness": staleness, "hidden": hidden})


def keep_what_was_not_loaded(
    in_use: Any, loaded: Any, moved: Iterable[str] = ()
) -> list[str]:
    """Keep an index in use that a new load went without, if a later one may take it.

    A manifest that is gone, as while a build puts the next index in place, or that
    cannot be read just now says nothing against the copy from before. That one is
    compared with its sources again, by the rule of every load. The files that count
    are those it was built from, the included ones of other protocols and of the
    library among them. When a tenth or more of them changed or are gone, or the
    excluded folders changed, it reads ``stale_major``, and the next model of the
    protocol is made from the sources; it stays in use even then, so that a call
    without a protocol keeps its scope. With fewer such files it reads ``stale_minor``
    and gives the model without those changes. A new ``.ivy`` file is no change of
    them: its model lacks the file until the next build.

    While no file of the protocol that an index holds can be looked at, and a closed
    folder is why for at least one, nothing says whether they changed, whether the load
    took the index again or not. It then keeps the staleness it had. Only when the
    excluded folders are known to have changed, or a file to be gone, does it take that
    of the load, by the rule above, which counts the hidden files as gone too. It gives
    the model whatever that is (:meth:`McpServerState._context_to_build_from`).

    Nothing is kept when the load took another folder for the workspace.

    Args:
        in_use: The ``WorkspaceContext`` from before.
        loaded: The new one. It receives each index that is kept.
        moved: Protocols, with or without an index in use, whose manifest brought the
            load.

    Returns:
        The protocols without the index on disk that a later load may take.
    """
    from ivy_lsp.core.workspace.context import WorkspaceContext

    for protocol, index in list(loaded.protocol_indexes.items()):
        before = in_use.protocol_indexes.get(protocol)
        if index is before or not _sources_are_hidden(index):
            continue
        staleness = index.staleness
        # A newer index than the one from before has no staleness but this load's.
        if before and before.manifest == index.manifest:
            staleness = _staleness_beside_hidden_files(
                before.staleness, staleness, index, loaded.workspace_root
            )
        loaded.protocol_indexes[protocol] = _kept(index, staleness, hidden=True)
        logger.warning(
            "[MCP-INDEX] A closed folder below %s hides the files of its stored index, "
            "which stays in use (%s)",
            os.path.dirname(index.index_dir),
            staleness.status,
        )
    left_out = {*in_use.protocol_indexes, *moved} - {*loaded.protocol_indexes}
    if not left_out or loaded.workspace_root != in_use.workspace_root:
        return []
    later = [
        protocol
        for protocol in sorted(left_out)
        if _a_later_load_may_take(loaded.workspace_root, protocol)
    ]
    for protocol in later:
        if protocol in in_use.protocol_indexes:
            index = in_use.protocol_indexes[protocol]
            hidden = _sources_are_hidden(index)
            staleness = WorkspaceContext._check_staleness(
                index.manifest, os.path.dirname(index.index_dir)
            )
            if hidden:
                staleness = _staleness_beside_hidden_files(
                    index.staleness, staleness, index, loaded.workspace_root
                )
            loaded.protocol_indexes[protocol] = _kept(index, staleness, hidden)
            loaded.index_refusals.pop(protocol, None)
            logger.warning(
                "[MCP-INDEX] The stored index of %s could not be loaded; the copy "
                "from before stays in use (%s%s)",
                protocol,
                staleness.status,
                "; a closed folder hides its files" if hidden else "",
            )
    return later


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
        # The builder owns the build thread; the timeout is a reporting deadline. The
        # token strings are literals HERE because the plugin's
        # TestReadinessTokensMatchTheEngine requires them verbatim in this file.
        # ``lambda`` keeps ``self._build_model`` late-bound. Both builders queue on the
        # process-wide build lock (``gate``), so one build runs at a time; a build's
        # deadline clock and generation start when it gets the lock (32 r3, 68).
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
        # Configured excludes only (every walk already prunes the names in
        # DEFAULT_EXCLUDE_DIRS), in the form the resolver writes them.
        self._exclude_paths = tuple(sorted(excluded_in_one_form(exclude_dirs, root)))

        # The tool context that build_tool_context() made. From then on it holds the
        # workspace context, which start_mcp() sets after it.
        self._tool_context: ToolContext | None = None
        self._own_workspace_context: Any = None
        # The load that sets it: prewarm() and start_mcp's synchronous path record it,
        # and the model and graph builds wait while it reads loading.
        self.stored_index_load = StoredIndexLoad()
        # The tool context a deferred start's first-use load hands the context to,
        # set by prewarm().
        self._load_target: ToolContext | None = None
        # A loaded copy of the stored indexes, and the manifests that were read and
        # brought nothing newer than it. They say nothing of another copy: an index
        # build of this process may put one in use that it loaded before them.
        self._seen_manifests: tuple[Any, dict[str, tuple[int, int, int]]] = (None, {})
        self._stored_index_look = threading.Lock()

    @property
    def workspace_context(self) -> Any:
        """The loaded stored indexes, or ``None``; the model and graph builds read them.

        Its tool context's own, once there is one: what ``ivy_index`` loads into that
        after a build is what the next model and graph are made from. That assignment
        and both builds hold the build lock. The one of a look before a tool call
        (:meth:`follow_workspace_files`) does not, and supersedes a build that runs.
        """
        if self._tool_context is None:
            return self._own_workspace_context
        return self._tool_context.workspace_context

    @workspace_context.setter
    def workspace_context(self, value: Any) -> None:
        """Set the loaded stored indexes, for the tools and the builds alike."""
        if self._tool_context is None:
            self._own_workspace_context = value
        else:
            self._tool_context.workspace_context = value

    # --- File finding ---

    def find_ivy_files(
        self, search_root: str, extra_paths: list[str] | None = None
    ) -> list[str]:
        """Find .ivy files respecting workspace include/exclude paths.

        When include_paths is set, walks only those subdirectories instead
        of scanning the entire workspace tree and post-filtering. A file that
        a walk meets where the link of a protocol's folder leads is named by
        its place below the link.

        Args:
            search_root: Root directory to search from.
            extra_paths: Additional relative paths to include in the scan
                regardless of workspace include_paths settings.
        """
        # Named from the workspace root, whichever folder a walk starts in.
        excluded = [os.path.join(self.root, path) for path in self._exclude_paths]
        if self._include_paths or extra_paths:
            all_paths = list(self._include_paths) if self._include_paths else []
            if extra_paths:
                all_paths.extend(p for p in extra_paths if p not in all_paths)
            if all_paths:
                results: list[str] = []
                for ip in all_paths:
                    sub = os.path.join(search_root, ip)
                    if os.path.isdir(sub):
                        for rel in _find_ivy_files_raw(sub, excluded):
                            results.append(os.path.join(ip, rel))
                if not results and self._include_paths:
                    logger.warning(
                        "include_paths %s yielded no .ivy files under %s",
                        self._include_paths,
                        search_root,
                    )
                found = sorted(set(results))
                return named_by_place(found, search_root, self._exclude_paths)
        found = _find_ivy_files_raw(search_root, excluded)
        return named_by_place(found, search_root, self._exclude_paths)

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
        """Build (or return cached) basename->[relative_paths] map of all .ivy files."""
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
        self.start_load_if_deferred()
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
        # Both calls poll on the event loop. The first requests a build if none is
        # queued or running (during the load, it queues behind the load) and returns at
        # once; the second waits on that build up to the bound and returns as soon as it
        # ends, with its value or None.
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

    def build_generations(self) -> BuildGenerations:
        """Return what a kept tool answer is dated by: the two builds' generations.

        Each builder's generation (:attr:`LazyAsyncBuilder.generation`, bumped
        by :meth:`invalidate_caches`) and whether it holds a value, so a model
        or graph landing after an answer read none dates it too. This process
        builds both whole; nothing here reads inside them, so a graph reader
        still reads only its copy.

        Returns:
            ``counters`` = (model generation, graph generation), which a run
            must not see move; ``held`` = (model held,
            graph held), which a cold run's own first build flips.
        """
        return BuildGenerations(
            counters=(self._model_builder.generation, self._graph_builder.generation),
            held=(
                self._model_builder.value is not None,
                self._graph_builder.value is not None,
            ),
        )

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
        """Bring this process's files and stored indexes to the disk, before a call.

        First it loads an index that a Language Server, a shell or another session
        built since (:meth:`_follow_stored_indexes`).

        Then the resolver looks at the folders its last walk read and, only when
        one moved, reads the files again. A file added or removed then also
        drops the cached file walk and the basename map, so a whole-model or
        directory reading counts what the resolver lists. The model and the
        requirement graph are kept: this process builds them whole, and
        rebuilds them after an index build.
        """
        self._follow_stored_indexes()
        if self._resolver is None:
            return
        refresh = self._resolver.refresh_if_moved()
        if refresh is not None and (refresh.added or refresh.removed):
            self._drop_file_caches()

    def _follow_stored_indexes(self) -> None:
        """Load the stored indexes again when the disk holds another one.

        A look at each protocol's manifest, which is what vouches for an index and
        takes its place last. Only one that moved or appeared since the last look is
        read. With the new copy, the model and the graph made from the old one are
        dropped, as after this process's own build; a call that needs them requests
        them. A build of several protocols elsewhere can bring this once for each of
        them, as this process's own build of all does.

        Two more things bring a load, each a look at files and no reading. One is a
        closed folder that can be entered again, when it was why the last load could
        look at no file that the protocol has in its index; until then only another
        manifest brings a load of that index. The other is a file that the last load
        missed and that is there again. An edit alone brings none.

        An index that cannot be loaded now leaves the one in use, and the next call
        looks at it again: its manifest is gone, as while a build puts the next in
        place, or cannot be read. The same holds for all of them when the load
        raises. One that is refused goes; so does, at the next reload, one whose
        protocol has no source any more. A copy kept while its manifest is gone, that
        is not out of date and holds no model, goes too once this process builds the
        model: that writes a manifest which every load refuses
        (``write_protocol_models``).

        The look is at the folder that the load took for the workspace. It can be
        another than this server's root; no load then takes the indexes below the
        root.

        Nothing is loaded before the first call that needs the stored indexes, nor
        after a first load that failed, and no build lock is taken: a build that runs
        is superseded. A second caller waits for the first one's load.
        """
        with self._stored_index_look:
            in_use = self.workspace_context
            if in_use is None:
                return
            seen_with, seen = self._seen_manifests
            if seen_with is not in_use:
                seen = {}
            stamps = _manifest_stamps(in_use.workspace_root)
            moved = self._other_indexes(in_use, stamps, seen)
            if not moved:
                self._seen_manifests = (in_use, stamps)
                return
            try:
                from ivy_lsp.core.workspace.context import WorkspaceContext

                loaded = WorkspaceContext.load(self.root)
            except Exception:
                logger.warning(
                    "[MCP-INDEX] The stored indexes could not be loaded again, for "
                    "%s; the copy from before stays in use, and the next call "
                    "tries again",
                    ", ".join(moved),
                    exc_info=True,
                )
                return
            for protocol in keep_what_was_not_loaded(in_use, loaded, moved):
                # Not seen yet: the next call looks at it again.
                stamps.pop(protocol, None)
            # Set before the builders are dropped, so that no build which read the
            # old copy lands. An index build of this process may have put another
            # copy in use meanwhile: the next call compares that one.
            if self.workspace_context is in_use:
                self.workspace_context = loaded
            self._seen_manifests = (loaded, stamps)
            self.invalidate_caches()
            logger.info(
                "[MCP-INDEX] Loaded the stored indexes again, for %s",
                ", ".join(moved),
            )

    @staticmethod
    def _other_indexes(
        in_use: Any,
        stamps: dict[str, tuple[int, int, int]],
        seen: dict[str, tuple[int, int, int]],
    ) -> list[str]:
        # The protocols to load again: the index on disk is another than the one in
        # use, or that one can be compared with its sources now, as it could not be. It
        # is not another after this process's own index build, which loads what it
        # wrote. A manifest that cannot be read leaves *stamps*, so that the next call
        # reads it again.
        from ivy_lsp.core.workspace.context import read_manifest

        moved = []
        for protocol, index in in_use.protocol_indexes.items():
            if isinstance(index, KeptIndex) and index.hidden:
                if not _sources_are_hidden(index):
                    stamps.pop(protocol, None)
                    moved.append(protocol)
            elif _a_missing_file_is_back(index):
                stamps.pop(protocol, None)
                moved.append(protocol)
        for protocol, stamp in list(stamps.items()):
            index = in_use.protocol_indexes.get(protocol)
            # One that was kept without its manifest is compared once that is back, and
            # not while its sources are hidden.
            kept = isinstance(index, KeptIndex) and not index.hidden
            if seen.get(protocol) == stamp and not kept:
                continue
            folder = os.path.join(in_use.workspace_root, "protocol-testing", protocol)
            manifest = read_manifest(stored_index_path(folder))
            if manifest is None:
                del stamps[protocol]
            elif index is None:
                if _a_later_load_may_take(in_use.workspace_root, protocol):
                    moved.append(protocol)
            elif kept or manifest != index.manifest:
                moved.append(protocol)
        return moved

    def _context_to_build_from(self) -> Any:
        """Give the stored indexes as the model and the graph are made from them.

        An index that reads ``stale_major`` is passed over for the sources of its
        protocol. While a closed folder hides those, the index is all there is, so it
        passes here for one that is a little out of date.

        Returns:
            :attr:`workspace_context`, or a copy of it with those indexes.
        """
        context = self.workspace_context
        hidden = {
            protocol: replace(
                index, staleness=replace(index.staleness, status="stale_minor")
            )
            for protocol, index in getattr(context, "protocol_indexes", {}).items()
            if isinstance(index, KeptIndex)
            and index.hidden
            and index.staleness.status == "stale_major"
        }
        if not hidden:
            return context
        logger.warning(
            "[MCP-INDEX] The model of %s is made from a stored index that is out of "
            "date: a closed folder hides the sources",
            ", ".join(sorted(hidden)),
        )
        context = copy.copy(context)
        context.protocol_indexes = {**context.protocol_indexes, **hidden}
        return context

    def _write_protocol_models(self, models):
        # Runs on the model build's thread, from build_mcp_model's one write site. One
        # generation check per call, before the per-protocol loop. The window between
        # this check and the write is accepted: an invalidate() landing inside it still
        # writes one stale model.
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

    def _wait_for_stored_index_load(self, subject: str, record_id: str) -> None:
        # Runs on a build's thread, after it took the build lock; the load never takes
        # that lock, so the wait cannot deadlock. A build is a first use: a deferred
        # load starts here, before the build reads the context. A record that reads not
        # started does not wait.
        self.start_load_if_deferred()
        load = self.stored_index_load
        if not load.is_loading():
            return
        logger.info("[MCP-INDEX] %s build waits for the stored-index load", subject)
        # The build's job record (*record_id*) reads queued while it waits. One
        # build of a builder runs at a time, so the record of that id is this build's.
        progress.update(
            record_id, phase="queued", detail="waiting for the stored-index load"
        )
        started = time.monotonic()
        ended = load.wait_until_not_loading()
        progress.update(record_id, phase="running", detail=None)
        logger.info(
            "[MCP-INDEX] %s build waited %.1f s for the stored-index load, which %s",
            subject,
            time.monotonic() - started,
            ended,
        )

    def _build_model(self):
        self._wait_for_stored_index_load("SemanticModel", self._model_builder.record_id)
        return build_mcp_model(
            workspace_context=self._context_to_build_from(),
            root=self.root,
            exclude_dirs=self._exclude_paths,
            resolver=self._resolver,
            find_ivy_files_fn=self.find_ivy_files_cached,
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
        self.start_load_if_deferred()
        if self.stored_index_load.is_loading():
            return await self._get_within_stored_index_load_wait(self._graph_builder)
        return await self._graph_builder.get()

    def _populate_semantic_model_from_graph(self, graph: Any) -> None:
        """Mirror RequirementGraph nodes into the SemanticModel.

        The RequirementGraph bridges domain-specific extraction data into the
        unified SemanticModel so that both models stay consistent.  This
        function only *adds* to the SemanticModel, never replaces it.  The
        graph's edges stay in the graph: the semantic model's only edges are
        calls.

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

            logger.info(
                "Bridged requirement graph into SemanticModel: "
                "%d requirements, %d actions, %d state vars",
                len(graph.requirements),
                len(graph.actions),
                len(graph.state_vars),
            )
        except Exception:
            logger.warning(
                "Failed to bridge requirement graph into SemanticModel",
                exc_info=True,
            )

    def _build_requirement_graph(self):
        self._wait_for_stored_index_load(
            "RequirementGraph", self._graph_builder.record_id
        )
        return build_requirement_graph(
            root=self.root,
            ivy_files=self.find_ivy_files_cached(self.root),
            resolver=self._resolver,
            include_paths=self._include_paths,
            exclude_dirs=self._exclude_paths,
            workspace_context=self._context_to_build_from(),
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
            exclude_paths=self._exclude_paths,
        )

    # --- Pre-warming ---

    def prewarm(self, tool_context: ToolContext | None = None) -> None:
        """Check the stored indexes at start, and pre-warm only when one is owed.

        Every manifest is read first. When each stored index can vouch and both
        pre-warm options are off, nothing more runs: the load record reads
        ``deferred``, and the stored indexes load at the first call that needs
        them. A fault pre-warms both stages, whatever the options say; otherwise
        either option on loads the indexes and builds its stage. A pre-warm runs in
        a background thread (rather than synchronously in start_mcp) so that the
        MCP stdio transport can begin accepting messages immediately: Claude
        Code's MCP connection timeout is 30 s, but indexing 5+ protocols can take
        50+ s.

        Args:
            tool_context: If provided, workspace_context will be set on both
                this McpServerState and the ToolContext once loading completes.
        """
        from ivy_lsp.core.workspace.context import read_stored_manifests

        # The first call's load after a deferred start hands the context here too.
        self._load_target = tool_context
        _cfg = get_config()
        _prewarm_model = _cfg.prewarm_model
        _prewarm_graph = _cfg.prewarm_graph

        try:
            faults = stored_index_faults(read_stored_manifests(self.root))
        except Exception as exc:
            logger.warning(
                "[MCP-INDEX] The start-time check of the stored indexes failed",
                exc_info=True,
            )
            faults = {"(check)": f"{type(exc).__name__}: {exc}"}
        if faults:
            logger.info(
                "[MCP-INDEX] Pre-warming: a stored index cannot vouch for this "
                "start: %s",
                "; ".join(f"{proto} ({why})" for proto, why in sorted(faults.items())),
            )
            _prewarm_model = _prewarm_graph = True
        elif not (_prewarm_model or _prewarm_graph):
            self.stored_index_load.mark_deferred()
            logger.info("[INDEX-MODEL-SKIPPED] Model pre-warm not requested")
            logger.info("[INDEX-GRAPH-SKIPPED] Graph pre-warm not requested")
            logger.info(
                "[MCP-PREWARM-SKIPPED] Stored indexes checked: they load at the "
                "first call that needs them"
            )
            return

        def _prewarm_fn():
            import asyncio as _asyncio

            # A stage that was not requested says so first, before the workspace load:
            # the config has already decided it, and a reader of that stage's tokens
            # then reads "off" at once rather than "building" while the load and the
            # other stage run.
            if not _prewarm_model:
                logger.info("[INDEX-MODEL-SKIPPED] Model pre-warm not requested")
            if not _prewarm_graph:
                logger.info("[INDEX-GRAPH-SKIPPED] Graph pre-warm not requested")

            # --- Phase 1: load workspace context (must run before model/graph) ---
            self._load_stored_indexes(tool_context, "the pre-warm thread")

            # --- Phase 2: pre-warm model and graph ---
            #
            # The bracketed tokens below are READINESS SENTINELS: panther-ivy-plugin's
            # hooks (mcp/indexing-ready.py, mcp/indexing-wait.py) poll this log for them
            # to decide whether a semantic model exists. One token asserts ONE outcome:
            # a token logged on both success and failure cannot be read, and its
            # consumers end up matching message prose they do not own. Three levels:
            #   start   [INDEX-PREWARM]  a stage/the thread is starting
            #   stage   [INDEX-{MODEL,GRAPH}-{READY,FAILED,DEADLINE,LATE,SKIPPED}]
            #           a reached stage ends in READY, in FAILED, or in DEADLINE
            #           followed later by LATE + READY or by FAILED. The builders log
            #           DEADLINE, LATE, FAILED and the READY of a late landing from
            #           their own threads. A stage that was not requested logs SKIPPED
            #           once, at the thread's start (above, before the workspace load),
            #           and nothing else.
            #   thread  [MCP-PREWARM-{SKIPPED,DONE,FAILED}]  exactly one per start:
            #           SKIPPED from prewarm() itself when the start defers the load
            #           (no thread runs), DONE or FAILED from this thread; LATE and
            #           READY may follow it (a build's timeout is a reporting deadline,
            #           not a kill)
            # A stage is "past its deadline" ONLY when that build's DEADLINE was logged:
            # a build another caller started is waited on like one the pre-warm started.
            # Keep every token a string LITERAL ending in "]": consumers grep for them
            # and match by substring, so the bracket is what keeps one token from
            # matching inside another. Pinned by tests/test_mcp_prewarm_sentinels.py and
            # by the plugin's parity test.
            loop = _asyncio.new_event_loop()
            stage = ""
            failed_stages: list[str] = []
            deadline_stages: list[str] = []

            def _stage_outcome(stage_name: str, value: Any, builder: Any) -> bool:
                """Classify a stage that returned; True when it produced a value."""
                if value is None:
                    # get() answers None at once when a build another caller started is
                    # running. Wait on it as a starter would: until it lands or its
                    # DEADLINE is logged, so "building" below always means "past its
                    # deadline".
                    loop.run_until_complete(builder.wait_for_active())
                    value = builder.value
                if value is not None:
                    return True
                if builder.get_status().get("state") == "building":
                    # Past its reporting deadline: the build runs on and the builder
                    # logs LATE + READY (or FAILED) itself. Move on to the next stage.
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
                # reader is left with only [INDEX-PREWARM] and takes it for "still
                # building".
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

    def start_load_if_deferred(self) -> bool:
        """Start the stored-index load a deferred start left to the first call.

        The first caller that finds the load record
        ``deferred`` turns it loading and starts the load on a background thread;
        any other caller, and every call once the load has started or ended, does
        nothing. A build or a reader then waits on this load as it waits on a
        start's pre-warm.

        Returns:
            True when this call started the load.
        """
        if not self.stored_index_load.start_if_deferred():
            return False
        logger.info(
            "[MCP-INDEX] Loading the stored indexes: the first call that needs them"
        )
        threading.Thread(
            target=self._load_stored_indexes,
            args=(self._load_target, "the first-use load thread"),
            name="mcp-first-use-load",
            daemon=True,
        ).start()
        return True

    def _load_stored_indexes(
        self, tool_context: ToolContext | None, thread_name: str
    ) -> None:
        """Load the stored indexes into this process, ending the load the record reads.

        Runs on a background thread, a start's pre-warm or the first call's load
        after a deferred start, once the record reads loading. The record reads
        loading until this ends it, and a build waits on it; the finally ends it,
        whatever escapes.

        Args:
            tool_context: The context whose ``workspace_context`` the load sets
                along with this state's, or None.
            thread_name: The thread running the load, for the failure that ends a
                load nothing else ended.
        """
        load = self.stored_index_load
        try:

            def _publish() -> None:
                # Runs under the record's lock as the load ends: assignments only.
                self.workspace_context = ws_ctx
                if tool_context is not None:
                    tool_context.workspace_context = ws_ctx
                    tool_context.workspace_context_error = None

            # An index build that finished during the load owes a reload: the stored
            # indexes are read again, the newer index on disk winning, while one is
            # owed, whether the read before it loaded or failed. Only the final context
            # reaches the holders, as the record ends.
            ws_ctx: Any = None
            protocols: list[str] | None = None
            loaded = False
            reloaded = False
            while True:
                try:
                    from ivy_lsp.core.workspace.context import WorkspaceContext

                    ws_ctx = WorkspaceContext.load(self.root)
                    protocols = ws_ctx.list_protocols() if ws_ctx.has_index() else None
                    if reloaded:
                        # Every build waits for the load, so none has read a context
                        # yet: only the file caches go. Invalidating a builder would
                        # discard a build that took the build lock during the load and
                        # waits on it.
                        self._drop_file_caches()
                    # Handing the context to its holders is part of the load: a raise
                    # here ends the record failed with its error, and Phase 2 still
                    # runs.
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
                    f"{thread_name} stopped before the stored-index load ended"
                )

    # --- ToolContext construction ---

    def build_tool_context(self) -> ToolContext:
        """Build a ToolContext wired to this state's methods.

        It also holds this state's ``workspace_context`` from here on.
        """
        ctx = ToolContext(
            root=self.root,
            staging_dir=self.staging_dir,
        )
        # Wire up callables backed by this state's methods
        ctx.find_ivy_files = self.find_ivy_files_cached
        ctx.get_exclude_paths = lambda: self._exclude_paths
        ctx.get_model = self.get_model
        ctx.get_model_or_none = self.get_model_or_none
        ctx.get_model_status = self.get_model_status
        ctx.get_stored_index_load = self.stored_index_load.snapshot
        ctx.start_stored_index_load = self.start_load_if_deferred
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
        ctx.build_generations = self.build_generations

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

        ctx.workspace_context = self.workspace_context
        self._tool_context = ctx
        return ctx


def create_mcp_app(ctx: ToolContext) -> Any:
    """Create a FastMCP application with all Ivy tools registered.

    Pure tool registration — no startup logic. Used by both the standalone
    MCP stdio mode and the HTTP sidecar mode.

    Args:
        ctx: Shared ToolContext with workspace state and helpers.

    Returns:
        A configured FastMCP instance, which refuses a call that names a
        parameter its tool does not have.
    """
    from ivy_lsp.mcp.tools import DeclaredParametersMCP, register_all_tools

    mcp = DeclaredParametersMCP("ivy-lsp", instructions=_MCP_INSTRUCTIONS)
    register_all_tools(mcp, ctx)
    return mcp
