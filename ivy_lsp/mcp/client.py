"""Sidecar client for the lazy bridge upgrade mechanism.

Handles:
- The held sidecar port, and what its host's /health said (get/set)
- Port file reading and workspace hash computation
- Sidecar health check and workspace validation
- One delegated call, over a client of its own (call_sidecar_once)

This module is imported by both mcp_server.py (monitor) and
tools/__init__.py (safe_tool delegation). It must NOT import
from either to avoid circular imports.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
import urllib.error
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, NamedTuple

from ivy_lsp.infra.observability import get_logger
from ivy_lsp.infra.utils.shared_folder import is_planted, read_own_text

logger = get_logger(__name__)


@dataclass(frozen=True)
class LostInFlight:
    """A delegated call whose reply was lost after ``session.call_tool`` was sent.

    Returned by :func:`call_sidecar_once` instead of ``None``, which means "the
    call was never sent; run it locally". A lost-in-flight call may still be
    running on the sidecar, unless ``host_ended`` says that the sidecar is gone,
    so the caller never re-runs it (Engine Landing 61, R2).

    Attributes:
        tool: The delegated tool's name.
        elapsed_s: Seconds from the send to the observed loss.
        cause: What ended the wait: the delegation deadline, or the exception
            (an exception group's leaves named).
        timed_out: True when the delegation deadline ended the wait: the host
            did not answer in time, as against a reply lost on the way.
        host_ended: True when nothing served the host's port right after the loss:
            the host has ended, as against a connection lost to one that lives.
    """

    tool: str
    elapsed_s: float
    cause: str
    timed_out: bool = False
    host_ended: bool = False


class HostEngine(NamedTuple):
    """What a host's ``/health`` answer said about the engine code it runs.

    Attributes:
        reported: Whether the answer carried an ``engine`` key; False for a
            host whose ``/health`` predates the field.
        engine: The report when it is a dict whose ``told`` is a bool, else
            ``None`` (not reported, or reported but unreadable).
    """

    reported: bool
    engine: dict | None


#: The rules a delegator holds a sidecar port by. Own: the port its session
#: slot names, a Language Server with the same Claude Code parent. Slot: the
#: port the workspace slot names, whichever host started last.
ROUTE_OWN = "own"
ROUTE_SLOT = "slot"

# --- Global sidecar state ---
# The held port and the rule that chose it, as one value: the monitor thread
# replaces it in a single assignment, so a reader never pairs a port with
# another port's rule.
_sidecar_route: tuple[int, str] | None = None
# The session id a host's /health answer named, kept with that host's port so
# a reader never pairs one host's id with another host's port.
_sidecar_host_session: tuple[int, str | None] | None = None
# The selection a host's /health answer stated, kept with that host's port the
# same way; None inside the pair when it stated none that can be read.
_sidecar_host_selection: tuple[int, dict | None] | None = None
# The engine code a host's /health answer reported, kept with that host's port
# the same way.
_sidecar_host_engine: tuple[int, HostEngine] | None = None
# When the held port's /health first timed out in its current run of timeouts,
# as (port, a time.monotonic() value); the monitor writes it alone.
_held_busy_since: tuple[int, float] | None = None
# The port the session slot names and why the monitor does not hold it (None
# while it does), or None when no session slot port was read; the monitor
# writes it alone, at every poll.
_own_host_status: tuple[int, str | None] | None = None


def get_sidecar_port() -> int | None:
    """Read the discovered sidecar port. Set by the monitor thread."""
    route = _sidecar_route
    return route[0] if route is not None else None


def set_sidecar_port(port: int | None) -> None:
    """Store a sidecar port with no rule of its own, or clear the held route.

    The monitor stores the port together with its rule
    (:func:`set_sidecar_route`). A port stored here is recorded under the
    workspace slot's rule, the one that asks nothing about whose host it is.
    """
    set_sidecar_route(None if port is None else (port, ROUTE_SLOT))


def get_sidecar_route() -> tuple[int, str] | None:
    """The held sidecar port and the rule that chose it, or ``None``.

    Returns:
        ``(port, ROUTE_OWN)`` or ``(port, ROUTE_SLOT)``.
    """
    return _sidecar_route


def set_sidecar_route(route: tuple[int, str] | None) -> None:
    """Replace the held route (monitor thread writes, safe_tool reads)."""
    global _sidecar_route
    _sidecar_route = route


def sidecar_route_rule(port: int) -> str | None:
    """The rule *port* is held by, or ``None`` when it is not the held port.

    For a caller that has already read the port and wants its rule: the answer
    is ``None`` if the monitor replaced the route in between.
    """
    route = _sidecar_route
    return route[1] if route is not None and route[0] == port else None


def held_busy_since(port: int) -> float | None:
    """When the held *port*'s ``/health`` first timed out in its current run.

    Returns:
        A ``time.monotonic()`` value, or ``None`` when *port* is not busy (or
        the record is of another port).
    """
    record = _held_busy_since
    return record[1] if record is not None and record[0] == port else None


def set_held_busy_since(port: int | None, since: float | None = None) -> None:
    """Record the first timeout of the held *port*; ``port=None`` forgets it."""
    global _held_busy_since
    _held_busy_since = None if port is None or since is None else (port, since)


def own_host_status() -> tuple[int, str | None] | None:
    """The session slot's port and why it is not held, as the monitor last saw.

    Returns:
        ``(port, reason)``, the reason ``None`` while the port is held by rule
        own; or ``None`` when the monitor read no session slot port (its
        parent is not a confirmed Claude Code process, or the slot names none).
    """
    return _own_host_status


def set_own_host_status(status: tuple[int, str | None] | None) -> None:
    """Replace the own-host status (the monitor writes it at every poll)."""
    global _own_host_status
    _own_host_status = status


#: The code a delegated result's warning starts with when another session's
#: Language Server answered a session that has one of its own.
SLOT_ANSWER_CODE = "slot_host_answered"


def slot_answer_warning(
    port: int, rule: str | None, host_session_id: str | None
) -> str | None:
    """The warning a call answered by another session's Language Server carries.

    Only a session whose session slot names a port has a Language Server of
    its own; a session without one uses the workspace slot's host as ADR 0003
    says, with no warning.

    Args:
        port: The port the call was sent to.
        rule: The rule *port* was held by at the send.
        host_session_id: The session id the host's ``/health`` named.

    Returns:
        ``slot_host_answered: …`` naming the host's session and port, this
        session's own port and why it was not used; ``None`` when *rule* is
        not the workspace slot's or the own-host status names no reason.
    """
    status = _own_host_status
    if rule != ROUTE_SLOT or status is None or status[1] is None:
        return None
    own_port, reason = status
    return (
        f"{SLOT_ANSWER_CODE}: answered by another session's Language Server "
        f"(session {host_session_id or 'not named'}, port {port}), not this "
        f"session's own (port {own_port}): its own Language Server {reason}"
    )


def set_sidecar_host_session(port: int | None, session_id: str | None) -> None:
    """Record the session id the host on *port* logs under, from its ``/health``.

    A pointer to the host's Session folder for a delegated call's rows; it
    never chooses a route. ``port=None`` forgets the record.
    """
    global _sidecar_host_session
    _sidecar_host_session = None if port is None else (port, session_id)


def sidecar_host_session(port: int) -> str | None:
    """The session id the host on *port* logs under, or ``None``.

    ``None`` when the host reported none, when its ``/health`` predates the
    field, or when the record is of another port.
    """
    record = _sidecar_host_session
    return record[1] if record is not None and record[0] == port else None


def _readable_selection(selection: Any) -> dict | None:
    """*selection* as ``{"group", "layers"}`` when it has that shape, else ``None``."""
    if not isinstance(selection, dict):
        return None
    group = selection.get("group")
    layers = selection.get("layers")
    if group is not None and not isinstance(group, str):
        return None
    if not isinstance(layers, list) or not all(isinstance(x, str) for x in layers):
        return None
    return {"group": group, "layers": sorted(layers)}


def set_sidecar_host_selection(port: int | None, selection: Any) -> None:
    """Record the selection the host on *port* stated in its ``/health``.

    A delegator sends a call only to a host whose layers in scope equal its
    own. A value without the ``{"group", "layers"}`` shape, ``None`` included,
    is kept as a host that states no selection. ``port=None`` forgets the
    record.
    """
    global _sidecar_host_selection
    _sidecar_host_selection = (
        None if port is None else (port, _readable_selection(selection))
    )


def sidecar_host_selection(port: int) -> dict | None:
    """The selection the host on *port* stated, or ``None`` when it stated none.

    ``None`` too when its ``/health`` predates the field, when the host had
    not yet restored its selection, or when the record is of another port.
    """
    record = _sidecar_host_selection
    return record[1] if record is not None and record[0] == port else None


def _readable_engine(engine: Any) -> dict | None:
    """*engine* when it is a dict whose ``told`` is a bool, else ``None``."""
    if isinstance(engine, dict) and isinstance(engine.get("told"), bool):
        return dict(engine)
    return None


def set_sidecar_host_engine(port: int | None, health: Mapping) -> None:
    """Record the engine code the host on *port* reported in its ``/health``.

    ``ivy_status`` compares it with this server's own. It never chooses a host; it
    keeps from the held one an ``ivy_index`` call that another engine would answer
    with a build. ``port=None`` forgets the record.

    Args:
        port: The host's port; ``None`` forgets the record.
        health: The host's decoded ``/health`` answer.
    """
    global _sidecar_host_engine
    _sidecar_host_engine = (
        None
        if port is None
        else (
            port,
            HostEngine("engine" in health, _readable_engine(health.get("engine"))),
        )
    )


def sidecar_host_engine(port: int) -> HostEngine | None:
    """What the host on *port* reported about its engine code, or ``None``.

    Args:
        port: The port asked about.

    Returns:
        The record; ``None`` when there is none or it is of another port.
    """
    record = _sidecar_host_engine
    return record[1] if record is not None and record[0] == port else None


def _runtime_dir() -> str:
    """The configured ``runtime_dir``, where both kinds of port file live."""
    # Lazy: the sidecar module imports this one, __main__ loads the sidecar
    # module on installs without the [mcp] extra, and the config module's
    # loader logs.
    from ivy_lsp.infra.config import get_config

    return get_config().runtime_dir


def port_file_path(ws_hash: str, port_dir: str | None = None) -> str:
    """The workspace slot: ``<port_dir>/ivy-mcp-{ws_hash}.port``.

    One file per workspace. Every sidecar host of the workspace writes it and
    the last to start holds it.

    Args:
        ws_hash: The workspace hash the file is keyed on.
        port_dir: Where the file lives; the configured ``runtime_dir`` when
            omitted.

    Returns:
        The file's path.
    """
    return os.path.join(port_dir or _runtime_dir(), f"ivy-mcp-{ws_hash}.port")


#: A session slot's name; :func:`session_slot_path` writes it and
#: :func:`list_session_slots` reads it back. The prefix keeps a session slot
#: outside ``ivy-mcp-*.port``, the pattern that selects workspace slots.
_SESSION_SLOT_NAME = "ivy-sidecar-{ws_hash}-{claude_pid}.port"
_SESSION_SLOT_RE = re.compile(
    r"^ivy-sidecar-(?P<ws_hash>[0-9a-f]+)-(?P<pid>\d+)\.port$"
)


def session_slot_path(
    ws_hash: str, claude_pid: int, port_dir: str | None = None
) -> str:
    """The session slot: ``<port_dir>/ivy-sidecar-{ws_hash}-{claude_pid}.port``.

    One file per Claude Code process and workspace. A sidecar host whose
    parent is that process writes it, and only the delegator with the same
    parent reads it, so a session's delegator can tell its own host from the
    host that last took the workspace slot.

    Args:
        ws_hash: The workspace hash.
        claude_pid: The Claude Code process both servers are children of.
        port_dir: Where the file lives; the configured ``runtime_dir`` when
            omitted.

    Returns:
        The file's path.
    """
    name = _SESSION_SLOT_NAME.format(ws_hash=ws_hash, claude_pid=claude_pid)
    return os.path.join(port_dir or _runtime_dir(), name)


def list_session_slots(
    ws_hash: str, port_dir: str | None = None
) -> list[tuple[str, int]]:
    """Every session slot of one workspace, with the pid in its name.

    Args:
        ws_hash: The workspace hash; another workspace's slots are not listed.
        port_dir: Where the files live; the configured ``runtime_dir`` when
            omitted.

    Returns:
        ``(path, claude_pid)`` pairs; empty when the directory cannot be read. A
        link or another user's file is not listed: no host of this user wrote it.
    """
    directory = port_dir or _runtime_dir()
    try:
        names = os.listdir(directory)
    except OSError:
        return []
    slots = []
    for name in names:
        match = _SESSION_SLOT_RE.match(name)
        path = os.path.join(directory, name)
        if match and match.group("ws_hash") == ws_hash and not is_planted(path):
            slots.append((path, int(match.group("pid"))))
    return slots


def _read_port(path: str) -> int | None:
    """The port a port file holds, or ``None``.

    ``None`` when the file is missing or corrupt, a link, or another user's: that
    port would send this session's calls to a server of theirs.
    """
    try:
        return int(read_own_text(path).strip())
    except (OSError, ValueError):
        return None


def read_port_file(
    port_dir: str | None = None, ws_hash: str | None = None
) -> int | None:
    """Read the sidecar port from ``<port_dir>/ivy-mcp-{ws_hash}.port``.

    Args:
        port_dir: Where the port file lives; the configured ``runtime_dir``
            when omitted (the directory ``_write_port_file`` writes to).
        ws_hash: The workspace hash the file is keyed on.

    Returns:
        The port, or ``None`` if the file is missing, corrupt, or *ws_hash*
        is None.
    """
    if ws_hash is None:
        return None
    return _read_port(port_file_path(ws_hash, port_dir))


def read_session_slot(
    ws_hash: str, claude_pid: int, port_dir: str | None = None
) -> int | None:
    """Read the port from the session slot of ``claude_pid`` and the workspace.

    Args:
        ws_hash: The workspace hash.
        claude_pid: The Claude Code process the slot is keyed on.
        port_dir: Where the file lives; the configured ``runtime_dir`` when
            omitted.

    Returns:
        The port, or ``None`` if the file is missing or corrupt.
    """
    return _read_port(session_slot_path(ws_hash, claude_pid, port_dir))


def _fetch_health_sync(port: int) -> dict | None:
    """Fetch sidecar ``/health`` (synchronous, for use via ``asyncio.to_thread``).

    Returns:
        The body, or ``None`` when no answer came: the connection was refused
        or reset, the status was not 200, or the body is not JSON.

    Raises:
        TimeoutError: No answer within the timeout, whether the connection was
            taken and the read timed out or the connect itself timed out
            (``urllib`` wraps that one in a ``URLError``). The host is busy:
            its port is there, and the loop that serves ``/health`` is held.
    """
    url = f"http://127.0.0.1:{port}/health"
    try:
        req = urllib.request.Request(url, method="GET")
        # The URL above is http to this machine itself; only its port varies. A proxy
        # is for reaching other machines, so the opener is given none.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=3) as resp:
            if resp.status == 200:
                return json.loads(resp.read().decode())
    except TimeoutError:
        logger.debug("Sidecar health check timed out on port %d (busy host)", port)
        raise
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, TimeoutError):
            logger.debug(
                "Sidecar health check timed out connecting to port %d (busy host)",
                port,
            )
            raise TimeoutError(f"/health on port {port} timed out") from exc
        logger.debug("Sidecar health check failed on port %d: %s", port, exc)
    except Exception as exc:
        logger.debug("Sidecar health check failed on port %d: %s", port, exc)
    return None


async def _fetch_health(port: int) -> dict | None:
    """Async wrapper around the synchronous health check.

    Raises:
        TimeoutError: As :func:`_fetch_health_sync` does, for a busy host.
    """
    return await asyncio.to_thread(_fetch_health_sync, port)


async def validate_sidecar_workspace(
    port: int,
    expected_root: str,
    owner_pid: int | None = None,
    *,
    quiet: bool = False,
) -> bool:
    """Check that the sidecar on *port* is one this delegator may hold.

    The answer of :func:`check_sidecar_host`, as a yes or no: a busy host is
    not one this delegator may adopt.

    Args:
        port: The sidecar's port.
        expected_root: This delegator's workspace root.
        owner_pid: When given, the Claude Code process the sidecar must serve.
        quiet: Skip the adoption warnings.

    Returns:
        Whether the sidecar qualifies.
    """
    check = await check_sidecar_host(port, expected_root, owner_pid, quiet=quiet)
    return check.verdict == HOST_QUALIFIES


#: What one ``/health`` read says about a sidecar host (:func:`check_sidecar_host`).
#: Qualifies: it answered with this workspace root (and owner, when asked).
#: Busy: its port is there and no answer came in time. Wrong: it answered for
#: another workspace root or Claude Code process. Gone: no answer at all.
HOST_QUALIFIES = "qualifies"
HOST_BUSY = "busy"
HOST_WRONG = "wrong"
HOST_GONE = "gone"


class HostCheck(NamedTuple):
    """The verdict of one ``/health`` read, and the body when it qualifies.

    Attributes:
        verdict: :data:`HOST_QUALIFIES`, :data:`HOST_BUSY`, :data:`HOST_WRONG`
            or :data:`HOST_GONE`.
        health: The ``/health`` body when the host qualifies, else ``None``.
    """

    verdict: str
    health: dict | None = None


async def check_sidecar_host(
    port: int,
    expected_root: str,
    owner_pid: int | None = None,
    *,
    quiet: bool = False,
) -> HostCheck:
    """Read the ``/health`` of the sidecar on *port* and judge it for this delegator.

    Args:
        port: The sidecar's port.
        expected_root: This delegator's workspace root, which the sidecar's
            ``workspace_root`` must equal.
        owner_pid: When given, the sidecar must also name this Claude Code
            process as the one it serves. A session slot left by a killed
            host can name a port a peer's host has since taken, and the root
            alone would accept that peer as the session's own.
        quiet: Skip the warnings about the sidecar's model status and
            budgets. They are for the poll that adopts a port, not for every
            later poll that finds it still qualifies.

    Returns:
        The verdict, with the body when it qualifies. A busy host is one whose
        ``/health`` timed out (:func:`_fetch_health_sync`); a gone host gave
        no answer; a wrong one answered without this workspace root, or for
        another Claude Code process.
    """
    try:
        health = await _fetch_health(port)
    except TimeoutError:
        return HostCheck(HOST_BUSY)
    if health is None:
        return HostCheck(HOST_GONE)
    sidecar_root = health.get("workspace_root", "")
    if not sidecar_root:
        logger.debug("Sidecar /health missing workspace_root")
        return HostCheck(HOST_WRONG)
    match = os.path.realpath(sidecar_root) == os.path.realpath(expected_root)
    if not match:
        # A sidecar that will not be used is not warned about: the monitor polls
        # a mismatched one repeatedly.
        logger.debug(
            "Workspace mismatch: ours=%s sidecar=%s", expected_root, sidecar_root
        )
        return HostCheck(HOST_WRONG)
    if owner_pid is not None and health.get("claude_code_pid") != owner_pid:
        logger.debug(
            "Sidecar on port %d serves Claude Code process %s, not ours (%d)",
            port,
            health.get("claude_code_pid"),
            owner_pid,
        )
        return HostCheck(HOST_WRONG)
    if quiet:
        return HostCheck(HOST_QUALIFIES, health)
    if health.get("model_status") == "error":
        logger.warning(
            "Sidecar on port %d reports its model status as error: %s",
            port,
            health.get("model_error"),
        )
    _compare_budgets(port, health.get("budgets"))
    return HostCheck(HOST_QUALIFIES, health)


def _compare_budgets(port: int, theirs: Any) -> None:
    """Warn once, naming each value, when the sidecar's budgets differ from ours.

    The delegator still waits its own computed deadline; this only makes a
    skew visible. A body without a ``budgets`` object is reported the same
    way, since its budgets cannot be compared with ours.

    Args:
        port: The sidecar's port, for the message.
        theirs: The ``budgets`` object from the sidecar's ``/health`` body.
    """
    if not isinstance(theirs, dict):
        logger.warning(
            "Sidecar on port %d reports no budgets object in /health; "
            "the delegator still waits its own deadline",
            port,
        )
        return
    from ivy_lsp.infra.config import get_config

    cfg = get_config()
    diffs: list[str] = []
    for key, ours in (
        ("tool_timeout_scale", cfg.tool_timeout_scale),
        ("delegation_margin", cfg.delegation_margin),
    ):
        if theirs.get(key) != ours:
            diffs.append(f"{key}: ours={ours} sidecar={theirs.get(key)}")
    their_tools = theirs.get("effective_tool_timeouts")
    their_tools = their_tools if isinstance(their_tools, dict) else {}
    our_tools = cfg.effective_tool_timeouts()
    for tool in sorted({*our_tools, *their_tools}):
        if our_tools.get(tool) != their_tools.get(tool):
            diffs.append(
                f"{tool}: ours={our_tools.get(tool)} sidecar={their_tools.get(tool)}"
            )
    if diffs:
        logger.warning(
            "Sidecar on port %d serves different tool budgets than this process "
            "(%s); the delegator still waits its own deadline",
            port,
            "; ".join(diffs),
        )


async def _cancel_safe_wait_for(coro, timeout):
    """Like ``asyncio.wait_for`` but prevents ``CancelledError`` from leaking.

    Uses ``asyncio.wait()`` + manual cancel instead of ``wait_for()``, so the
    cancellation happens on a child task — not on the transport-bound calling
    task.  This prevents ``CancelledError`` from disrupting the HTTP/SSE
    connection that delivers the timeout response to the client.

    Past the timeout (``None`` sets none), and when the calling task is itself
    cancelled, by ``task.cancel()`` or by a cancelled scope around it, the child
    task is cancelled and waited for, so what it started is stopped before this
    raises: ``TimeoutError`` for the timeout, the caller's own cancel for the
    cancel. A second cancel of the caller cancels the child again, which cuts a
    process's grace short, and is raised at once.

    A done-callback is registered before cancellation to consume orphaned
    results from ``run_in_executor`` tasks that complete after the timeout.
    Without this, the completed task's result can flow back into the MCP SDK's
    request handler and trigger a second ``message.respond()`` call, crashing
    the server with ``AssertionError: Request already responded to``.
    """
    task = asyncio.ensure_future(coro)
    try:
        done, _ = await asyncio.wait({task}, timeout=timeout)
    except asyncio.CancelledError:
        await _stop_task(task, "of the cancelled call")
        raise
    if task in done:
        return task.result()
    await _stop_task(task, f"timed out after {timeout:g} s")
    raise asyncio.TimeoutError()


async def _stop_task(task: asyncio.Future, which: str) -> None:
    """Cancel *task* and wait until it has ended; its outcome is only logged.

    The wait is shielded from the cancelled scope the MCP library runs a
    cancelled call in, where every later wait is cancelled again.

    Args:
        task: The task.
        which: Which task it is, for the log line.

    Raises:
        asyncio.CancelledError: The calling task was cancelled while this
            waited. *task* was cancelled a second time.
    """
    import anyio

    def _discard_result(t):
        # Inspect the task, never ``t.result()``: on a cancelled task that
        # raises CancelledError, a BaseException, which escaped this callback
        # and made asyncio log ``Exception in callback`` at ERROR on every
        # timeout (Engine Landing 14).
        if t.cancelled():
            logger.debug("[WAIT-STOPPED] the task %s ended cancelled", which)
        elif t.exception() is not None:
            logger.debug(
                "[WAIT-STOPPED] discarded %r from the task %s", t.exception(), which
            )
        else:
            logger.debug(
                "[WAIT-STOPPED] discarded the late result of the task %s", which
            )

    task.add_done_callback(_discard_result)
    task.cancel()
    with anyio.CancelScope(shield=True):
        try:
            await asyncio.wait({task})
        except asyncio.CancelledError:
            task.cancel()
            raise


#: The bound on asking whether a host still listens. One that does, or a system
#: that refuses, answers at once.
_LISTENS_WITHIN_S = 2.0

# ``call_sidecar_once``'s marker for "no reply received".
_NO_REPLY = object()


def _describe_failure(exc: BaseException | None) -> str:
    """Name a delegation failure for a log line and ``LostInFlight.cause``.

    Args:
        exc: The failure. An exception group is named by its leaves, because
            the transport's anyio task groups wrap every exception that crosses
            them, once per group (Engine Landing 14).

    Returns:
        ``"Type: message"``, or ``"ExceptionGroup of [Type: message, ...]"``.
    """
    if exc is None:
        return "no exception recorded"
    # Lazy, like this module's other cross-module imports; sidecar.py imports
    # neither this module nor tools/__init__.py at load time.
    from ivy_lsp.mcp.sidecar import _exception_leaves

    def name(leaf: BaseException) -> str:
        text = str(leaf)
        return f"{type(leaf).__name__}: {text}" if text else type(leaf).__name__

    leaves = list(_exception_leaves(exc))
    if leaves == [exc]:
        return name(exc)
    return f"{type(exc).__name__} of [{', '.join(name(leaf) for leaf in leaves)}]"


async def _has_ended(port: int) -> bool:
    """Whether the host on *port* is gone, told from a host that only fell silent.

    The system refuses a connection to a port of this machine that nobody listens
    on, and a process stops listening when it ends, however it ended. A host that
    is busy or stands still still listens. A port that another program has taken
    since reads as a host that lives.

    Args:
        port: The host's port on 127.0.0.1.

    Returns:
        True when the connection was refused.
    """
    try:
        _reader, writer = await asyncio.wait_for(
            asyncio.open_connection("127.0.0.1", port), _LISTENS_WITHIN_S
        )
    except ConnectionRefusedError:
        return True
    except OSError as exc:  # The wait's TimeoutError is one too.
        logger.debug("[SIDECAR-CLIENT] port %d did not answer: %s", port, exc)
        return False
    writer.close()
    return False


async def _forward_cancel(
    session: Any, request_id: Any, tool_name: str, within: float
) -> None:
    """Tell the sidecar that the caller cancelled a call it was sent.

    The SDK sends nothing when the wait for a reply is cancelled, so the sidecar
    would run the call to its own deadline. The notification leaves once the sidecar
    has begun its reply to the call (:mod:`ivy_lsp.mcp.reply_connection`): one that
    arrived before its call would stop nothing. The ping is answered only once the
    sidecar has read the notification; closing the connection before that could
    stop the notification on its way out.

    A failure is logged, never raised. In a cancelled scope nothing is sent and
    nothing logged: the connection was closed with the scope.

    Args:
        session: The call's client session.
        request_id: The id the call was sent under.
        tool_name: The tool, for the log line.
        within: Seconds the sidecar has to answer.
    """
    if not isinstance(request_id, int):
        logger.debug("[SIDECAR-CANCEL] %s: the call has no known id", tool_name)
        return
    import anyio
    from mcp import types  # type: ignore[import-not-found]

    lost = (
        "[SIDECAR-CANCEL] %s: the cancel may not have reached the sidecar (%s), "
        "which may still run the call"
    )
    try:
        with anyio.move_on_after(within):
            await session.send_notification(
                types.ClientNotification(
                    types.CancelledNotification(
                        params=types.CancelledNotificationParams(
                            requestId=request_id, reason="the caller cancelled the call"
                        )
                    )
                )
            )
            await session.send_ping()
            logger.debug("[SIDECAR-CANCEL] %s: the cancel was forwarded", tool_name)
            return
        logger.warning(lost, tool_name, f"no answer within {within:g} s")
    except Exception as exc:
        logger.warning(lost, tool_name, _describe_failure(exc))


async def call_sidecar_once(
    port: int,
    tool_name: str,
    kwargs: dict,
    deadline: float,
    meta: dict[str, Any] | None = None,
) -> Any:
    """Make one delegated call on a fresh connection to the sidecar.

    The call is split where ``session.call_tool`` is invoked (Engine Landing
    61, R2):

    - **Pre-send:** connect, ``initialize`` and ``list_tools``, bounded
      together by ``sidecar_handshake_timeout`` (R7). ``list_tools`` runs on
      every call: each call opens a fresh session, whose ``call_tool`` would
      otherwise fetch the tool list itself to validate the reply, after the
      send. A failure, or the bound expiring, returns ``None``: nothing
      started on the sidecar, so the caller runs the tool locally.
    - **Post-send:** the wait for the reply, bounded by *deadline*. The wait
      expiring, an SSE cut, an exception group out of the transport or any
      other exception returns :class:`LostInFlight`: the sidecar may still be
      running the call, so it must never be re-run.

    A sidecar whose process ends closes its connections, and the wait ends then,
    not at *deadline* (:mod:`ivy_lsp.mcp.reply_connection`). One that is slow, or
    stands still, keeps them open and is waited for. A connection that ended is
    followed by one look at the sidecar's port, which tells a sidecar that has
    ended from a reply that was cut off (``host_ended``).

    Once the outcome is known (a reply received, a :class:`LostInFlight`, or a
    pre-send failure), the transport's teardown gets ``sidecar_handshake_timeout``
    as a grace (ruling P5). A teardown that outlasts it, like a frozen
    sidecar's DELETE, is cut with one WARNING, and the known outcome is
    returned unchanged. A reply that fully arrived is therefore always
    returned: when the teardown then raises, with one WARNING, and when it is
    cut, with the cut's WARNING (ruling P4).

    A cancel of the calling task propagates from either phase. One that lands
    while the reply is awaited is first forwarded to the sidecar
    (:func:`_forward_cancel`), which then stops the call. The forward and the
    teardown share one ``sidecar_handshake_timeout``, so a frozen sidecar holds a
    cancelled caller no longer than that. A cancel that comes from a cancelled
    scope around this call is not forwarded: the scope closes the connection,
    which was opened inside it, at once. A caller whose scope may be cancelled
    while the sidecar works runs this in a task of its own, with
    :func:`_cancel_safe_wait_for`. The *deadline* forwards nothing: the sidecar's
    run goes on, and a repeat of the same call may be answered from it.

    The bounds are anyio scopes around awaits in this task, and a scope that cuts
    can absorb a ``task.cancel()`` that lands beside the cut; such a cancel is
    raised once the connection is closed. The SDK's ``send_request`` drops its
    response stream on the way out, so a reply arriving after *deadline* is never
    delivered into the caller.

    Args:
        port: The sidecar's MCP port on 127.0.0.1.
        tool_name: The tool to call.
        kwargs: The call's arguments.
        deadline: The delegation deadline in seconds: how long to wait for the
            reply once the call is sent. Also the transport's
            ``sse_read_timeout`` (R6).
        meta: The request's ``_meta``, sent with the call when given. A host
            that does not know a key ignores it.

    Returns:
        The sidecar's ``CallToolResult``; ``None`` when the call was never
        sent; or a :class:`LostInFlight` when it was sent and no reply came.

    Raises:
        asyncio.CancelledError: The calling task was cancelled.
    """
    caller = asyncio.current_task()
    cancels_before = caller.cancelling() if caller is not None else 0
    cancelled = False
    handshake: float | None = None
    handshake_expired = False
    sent_at: float | None = None
    reply: Any = _NO_REPLY
    timed_out = False
    lost_after: float | None = None
    # Raised inside the session, recorded before the exits run: a teardown cut
    # by the grace would otherwise replace it on its way out.
    body_failure: Exception | None = None
    # What came out of the transport and its exits.
    failure: Exception | None = None
    teardown_cut = False
    try:
        import anyio
        from mcp import ClientSession  # type: ignore[import-not-found]
        from mcp.client.streamable_http import (
            streamablehttp_client,  # type: ignore[import-not-found]
        )

        from ivy_lsp.infra.config import get_config
        from ivy_lsp.mcp.reply_connection import reply_reporting_client

        handshake = get_config().sidecar_handshake_timeout
        url = f"http://127.0.0.1:{port}/mcp"
        # No deadline until the outcome is known; then the exits get the grace.
        with anyio.CancelScope() as teardown_scope:
            async with streamablehttp_client(
                url,
                sse_read_timeout=deadline,
                httpx_client_factory=reply_reporting_client,
            ) as (read, write, _):
                async with ClientSession(read, write) as session:
                    try:
                        # The transport opens no connection before initialize
                        # sends its POST, so this one scope bounds connect too.
                        with anyio.move_on_after(handshake) as handshake_scope:
                            await session.initialize()
                            await session.list_tools()
                        handshake_expired = handshake_scope.cancelled_caught
                        if not handshake_expired:
                            sent_at = time.monotonic()
                            # The SDK's counter: the id of the next request. It
                            # offers no public way to learn a request's id.
                            request_id = getattr(session, "_request_id", None)
                            with anyio.move_on_after(deadline) as wait_scope:
                                if meta is None:
                                    reply = await session.call_tool(tool_name, kwargs)
                                else:
                                    reply = await session.call_tool(
                                        tool_name, kwargs, meta=meta
                                    )
                            if wait_scope.cancelled_caught:
                                timed_out = True
                                lost_after = time.monotonic() - sent_at
                    except Exception as exc:
                        body_failure = exc
                        if sent_at is not None:
                            lost_after = time.monotonic() - sent_at
                        teardown_scope.deadline = anyio.current_time() + handshake
                        raise
                    except asyncio.CancelledError:
                        # A scope that cuts this wait has no time left; else the
                        # caller itself was cancelled.
                        cancelled = anyio.current_effective_deadline() > float("-inf")
                        # The teardown gets what the forward leaves of the bound.
                        close_by = anyio.current_time() + handshake
                        try:
                            if sent_at is not None:
                                await _forward_cancel(
                                    session, request_id, tool_name, handshake
                                )
                        finally:
                            teardown_scope.deadline = close_by
                        raise
                    teardown_scope.deadline = anyio.current_time() + handshake
        teardown_cut = teardown_scope.cancelled_caught
    except Exception as exc:
        # Classified below, with one WARNING. A cancel of the caller never lands
        # here: CancelledError, and a group holding one, are BaseExceptions.
        failure = exc
        logger.debug(
            "[SIDECAR-CLIENT] %s: the delegation raised %s the send",
            tool_name,
            "before" if sent_at is None else "after",
            exc_info=exc,
        )
        if sent_at is not None and lost_after is None:
            lost_after = time.monotonic() - sent_at

    if cancelled or (caller is not None and caller.cancelling() > cancels_before):
        # A cut above, or the end of the connection while the cancel was forwarded,
        # absorbed a cancel of the caller. One of a scope around the caller is raised
        # by the next wait, under that scope's own mark.
        await asyncio.sleep(0)
        raise asyncio.CancelledError()

    if failure is None:
        failure = body_failure
    if teardown_cut:
        logger.warning(
            "[SIDECAR-CLIENT] %s: the transport's teardown outlasted the %g s "
            "grace (sidecar_handshake_timeout) and was cut; keeping the outcome",
            tool_name,
            handshake,
        )
    if sent_at is None:
        why = (
            f"no handshake within the {handshake:g} s sidecar_handshake_timeout"
            if handshake_expired
            else _describe_failure(failure)
        )
        logger.warning(
            "[SIDECAR-ERROR] %s: the call was not sent (%s); running it locally",
            tool_name,
            why,
        )
        return None
    if reply is not _NO_REPLY:
        # P4: a reply that fully arrived is the outcome, whatever the teardown
        # did afterwards; nothing after this point can make it lost-in-flight.
        if failure is not None:
            logger.warning(
                "[SIDECAR-ERROR] %s: the transport failed after the reply arrived "
                "(%s); returning the reply",
                tool_name,
                _describe_failure(failure),
            )
        return reply
    elapsed = lost_after if lost_after is not None else time.monotonic() - sent_at
    host_ended = False
    if timed_out:
        cause = f"no reply within the {deadline:g} s delegation deadline"
        logger.warning(
            "[SIDECAR-TIMEOUT] %s timed out after %.1fs, the %g s delegation "
            "deadline; the reply is lost and the call is not re-run locally",
            tool_name,
            elapsed,
            deadline,
        )
    else:
        cause = _describe_failure(failure)
        host_ended = await _has_ended(port)
        logger.warning(
            "[SIDECAR-LOST] %s: the reply was lost %.1f s after the send (%s); "
            "the call is not re-run locally",
            tool_name,
            elapsed,
            f"{cause}; nothing serves port {port} any more" if host_ended else cause,
        )
    return LostInFlight(
        tool=tool_name,
        elapsed_s=elapsed,
        cause=cause,
        timed_out=timed_out,
        host_ended=host_ended,
    )
