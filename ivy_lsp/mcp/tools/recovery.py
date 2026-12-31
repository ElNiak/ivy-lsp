"""Recovery: a repeat call answered from an earlier or concurrent run of the same call.

A call of a tool whose ``_TOOL_METADATA`` row says ``recovers`` -- the 14
read-only tools -- is "the same call" as another when their fingerprints are
equal: the arguments with the tool's own defaults filled in, as JSON with
sorted keys, ``timeout`` dropped. A tool body may register
its own fingerprint and freshness check (:func:`register`), as ``ivy_verify``
registers its cache key and its closure check, and, beside the workspace stamp,
``ivy_coverage`` the count of baselines its body read or wrote and the version of
the stored read-backs, and ``ivy_rfc`` the version of the read-backs it read. One
mode of a covered tool is made anew by each call, ``ivy_diagnostics``'s dashboard:
a check changes its answer and no file.

In the process that runs the work, before any concurrency slot
(:func:`answer_or_claim`):

- the newest finished run of the same call that kept its result within
  ``progress_retention``, with its inputs unchanged, answers the call: its
  result, copied, with ``recovered_from`` (the run's call id) and
  ``completed_at`` (the run's finish, ISO 8601) -- two keys that leave
  ``ivy_coverage``'s own ``recovered`` list alone -- which
  ``safe_tool`` shapes again for this call. No tool body runs,
  so no ledger row, journal row or cache entry is written: the run wrote them;
- else an unfinished run of the same call is waited on, this call's record
  ``queued`` with ``waiting on <call_id>``, up to this call's own deadline, and
  the look is taken again, so two repeats of one call share one run;
- else the call claims its fingerprint and runs. A run that finishes ``done``
  with an outcome :func:`~ivy_lsp.mcp.outcome.is_cacheable` accepts -- the verify
  cache's own test, never a second list -- keeps its result,
  copied before this call's own shaping, in its record's ``result`` slot with
  a freshness stamp (:func:`keep`, :func:`finish`). One slot per call, dropped
  with its record; no size cap.

"Inputs unchanged": no ``.ivy`` file of the workspace changed since the
run finished -- each file's size and modification time, over the context's
``find_ivy_files`` list with the files that the active workspace leaves out --
nor any requirement manifest that ``find_manifests``
finds (each ``*_requirements.yaml`` outside the folders it leaves out, looked for
when the ``.ivy`` list or the project's excluded folders differ from the ones read
last, or a folder that was searched has changed since, and stat-checked at every
stamp), and the context's build generations
(``ToolContext.build_generations``, and a Language Server's deep-index run,
the build of its requirement graph) are the same. Coarse by choice: any edit
voids every recovery. The workspace root and the active selection's layers
date an answer too, and a run during which a file changed keeps nothing. A
context that cannot tell its generations keeps nothing either: no evidence is
never evidence that nothing changed.
"""

from __future__ import annotations

import asyncio
import copy
import functools
import hashlib
import json
import os
import threading
import time
import weakref
from dataclasses import dataclass
from typing import Any, Callable, Iterable

from ivy_lsp.core.semantic.rfc_annotations import find_manifests
from ivy_lsp.core.workspace.active_workspace import selection_summary
from ivy_lsp.infra.observability import get_logger, get_session_id
from ivy_lsp.infra.observability.core import get_call_id
from ivy_lsp.infra.progress import FINISHED_PHASES, progress
from ivy_lsp.mcp import outcome as _outcome

logger = get_logger(__name__)

#: Seconds between two looks at the record a waiting retry waits on.
JOIN_POLL_S = 0.1

#: What a lost-in-flight message gains when a retry recovers: it
#: replaces the message's final period.
_RETRY_CLAUSE = (
    " — retrying the same call within {retention:g} s returns its result if it "
    "does, while the engine keeps running and no Ivy file changes."
)

#: What a message gains when the call may have left an experiment behind.
_LOOK_FIRST = (
    "The experiment writes to {experiment}: look there before you make the same call "
    "again."
)


@dataclass(frozen=True)
class _Override:
    """A tool body's own freshness check, and its own fingerprint if it has one."""

    is_fresh: Callable[[Any], bool]
    fingerprint: Callable[[dict], str | None] | None = None
    workspace: bool = False
    per_run: Callable[[dict], None] | None = None


#: Keyed by the tool body (the function ``safe_tool`` wraps), so each
#: registration's closure keeps its own, and a dropped one goes with it.
_overrides: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def register(
    body: Callable,
    *,
    is_fresh: Callable[[Any], bool],
    fingerprint: Callable[[dict], str | None] | None = None,
    workspace: bool = False,
    per_run: Callable[[dict], None] | None = None,
) -> None:
    """Give one tool body its own freshness check, and its own fingerprint.

    The body notes the stamp of each result it may keep (:func:`note_stamp`);
    a run whose body noted none keeps nothing, and neither does one whose
    noted stamp no longer holds at its finish (noted versus finish: what the
    body read moved while it ran).

    Args:
        body: The function ``safe_tool`` wraps (a wrapper's ``__wrapped__``).
        is_fresh: A noted stamp to whether its result still holds; called off
            the event loop, at the run's finish and at each lookup.
        fingerprint: The call's arguments, defaults filled in, to the call's
            fingerprint, None for a call that is never recovered; omitted,
            the generic fingerprint.
        workspace: Whether the workspace stamp dates the result too, as it
            dates a tool that registers nothing; False when the noted stamp
            replaces it (``ivy_verify``'s closure check).
        per_run: Removes, in place, what a result holds about the run that
            produced it and its caller alone (``ivy_verify``'s journal rows).
            A recovered answer keeps those fields only when its call's session
            and ``protocol`` equal the run's, whose caller they belong to.
    """
    _overrides[body] = _Override(is_fresh, fingerprint, workspace, per_run)


def note_stamp(stamp: Any) -> None:
    """Note the freshness stamp of the result the current call will return.

    For the body of a tool registered with :func:`register`; outside a call it
    does nothing.

    Args:
        stamp: What the tool's ``is_fresh`` judges the result by.
    """
    call_id = get_call_id()
    if call_id is not None:
        progress.set_stamp(call_id, stamp)


class JoinTimeout(asyncio.TimeoutError):
    """A retry's deadline passed while the run it waited on still ran.

    Attributes:
        awaited: The id of the record it waited on.
    """

    def __init__(self, awaited: str) -> None:
        """Name the record waited on.

        Args:
            awaited: The record's id.
        """
        super().__init__(f"timeout while waiting on {awaited}")
        self.awaited = awaited


def timeout_detail(exc: BaseException) -> str:
    """Return the detail a call's record finishes with on a timeout.

    Args:
        exc: The timeout raised.

    Returns:
        ``timeout while waiting on <call_id>`` for a retry whose deadline
        passed while it waited; ``timeout`` otherwise.
    """
    return str(exc) if isinstance(exc, JoinTimeout) else "timeout"


def timeout_message(exc: BaseException, timeout: float) -> str:
    """Return the message a timed-out call's client reads.

    Args:
        exc: The timeout raised.
        timeout: The call's runner deadline, in seconds.

    Returns:
        For a retry whose deadline passed while it waited, that it waited on
        another run of the same call and never ran; else the
        plain timeout.
    """
    said = f"Tool timed out after {timeout:.0f}s"
    if isinstance(exc, JoinTimeout):
        return (
            f"{said} waiting on {exc.awaited}, another run of the same call; "
            "this call never ran."
        )
    return said


@dataclass
class Claim:
    """What one call is in recovery.

    Attributes:
        budget: The seconds left of the call's deadline after any wait.
        fingerprint: Set when the call claimed its fingerprint and runs; a run
            that may keep its result.
        override: The tool body's registration (:func:`register`), whose body
            notes its own stamp; None for a tool the workspace alone dates.
        start_stamp: The workspace stamp taken as the run starts, for a tool
            the workspace dates.
        result: The recovered result, already copied and marked; None when the
            call runs.
        recovered_from: The id of the run the result came from.
        protocol: The call's ``protocol`` argument, which the run's own rows
            are filed under.
    """

    budget: float
    fingerprint: str | None = None
    override: _Override | None = None
    start_stamp: Any = None
    result: dict | None = None
    recovered_from: str | None = None
    protocol: Any = None


@dataclass(frozen=True)
class Kept:
    """A run's result as a repeat call reads it back.

    Attributes:
        result: A copy of the result, taken before the call's own shaping.
        stamp: What its freshness is judged by.
        size: Its size in bytes, as JSON.
        owner: ``(session, protocol)``: the run's caller's session and the
            call's ``protocol``.
    """

    result: dict
    stamp: Any
    size: int
    owner: tuple = (None, None)


async def answer_or_claim(
    tool_name: str,
    call_id: str,
    body: Callable,
    call: dict,
    ctx: Any,
    *,
    covered: bool,
    budget: float,
) -> Claim:
    """Answer a call from a run of the same call, wait on one, or claim it to run.

    Args:
        tool_name: The tool's name, its record's name.
        call_id: The call's id, its record's id.
        body: The tool body, which may have its own fingerprint.
        call: The call's arguments with the tool's own defaults filled in.
        ctx: The tool context, whose files and generations date an answer.
        covered: Whether the tool recovers (``_TOOL_METADATA``'s ``recovers``).
        budget: The call's runner deadline, which bounds any wait.

    Returns:
        The call's :class:`Claim`: a recovered result, or a run, claimed when
        the call is covered and can be dated. Its budget is *budget* less the
        wait, for a call that waited; else *budget* itself.

    Raises:
        JoinTimeout: The deadline passed while the run waited on still ran,
            or the wait left this call no time to run in.
    """
    started = time.monotonic()
    if not covered:
        return Claim(budget=budget)
    fingerprint = _fingerprint(body, call)
    if fingerprint is None:
        return Claim(budget=budget)
    override = _overrides.get(body)
    waited = False
    awaited: str | None = None
    while True:
        stored = progress.stored_run(tool_name, fingerprint)
        if stored is not None and await _is_fresh(override, stored["stamp"], ctx):
            result = copy.deepcopy(stored["result"])
            _drop_rows_of_another(
                override, result, stored["owner"], _owner(call_id, call.get("protocol"))
            )
            result["recovered_from"] = stored["id"]
            result["completed_at"] = stored["finished_at"]
            return Claim(
                budget=_left(budget, started, waited),
                result=result,
                recovered_from=stored["id"],
            )
        if waited and awaited is not None and _left(budget, started, waited) <= 0:
            raise JoinTimeout(awaited)
        # Stamped before the claim: a call that cannot be
        # dated keeps nothing, so it claims nothing and makes no twin wait.
        start_stamp = None
        if _dated_by_workspace(override):
            start_stamp = await asyncio.to_thread(_stamp_or_none, ctx)
            # The stamp takes time of its own: a waiter it leaves no budget
            # times out here, before it claims.
            if waited and awaited is not None and _left(budget, started, waited) <= 0:
                raise JoinTimeout(awaited)
            if start_stamp is None:
                return Claim(budget=_left(budget, started, waited))
        awaited = progress.claim(call_id, fingerprint)
        if awaited is None:
            return Claim(
                budget=_left(budget, started, waited),
                fingerprint=fingerprint,
                override=override,
                start_stamp=start_stamp,
                protocol=call.get("protocol"),
            )
        progress.update(call_id, phase="queued", detail=f"waiting on {awaited}")
        await _wait_for(awaited, started + budget)
        waited = True


def _left(budget: float, started: float, waited: bool) -> float:
    """The seconds a call has left: *budget* less the wait, when it waited."""
    return budget - (time.monotonic() - started) if waited else budget


def _owner(call_id: str, protocol: Any) -> tuple:
    """Return ``(session, protocol)`` for the call of *call_id*.

    The session is the caller's: on a host, the ``caller_session`` its record
    holds (None when the delegator named none); for a call made here, this
    process's own session id.
    """
    view = progress.get(call_id)
    extra = view["extra"] if view is not None else {}
    if "caller_session" in extra:
        return extra["caller_session"], protocol
    return get_session_id(), protocol


def _drop_rows_of_another(
    override: _Override | None, result: dict, run: Any, this: tuple
) -> None:
    """Drop a recovered *result*'s per-run fields unless *this* call owns the run.

    The run's rows and their warnings belong to its
    caller, in the home its ``protocol`` names, so they stay only when this
    call's session and ``protocol`` equal the run's; a session neither side
    can name owns nothing.
    """
    if override is None or override.per_run is None:
        return
    if run is not None and run[0] is not None and tuple(run) == this:
        return
    override.per_run(result)


async def keep(
    claim: Claim, tool_name: str, call_id: str, result: Any, ctx: Any
) -> Kept | None:
    """Copy a run's result for a repeat call, when one may read it back.

    Called once the body returned, before the call's own shaping changes the
    result.

    Args:
        claim: The call's claim; only a claimed run keeps anything.
        tool_name: The tool's name, for its outcome.
        call_id: The call's id, whose record holds a noted stamp.
        result: What the body returned.
        ctx: The tool context, for the stamp at the run's finish.

    Returns:
        The copy and its stamp, or None: the call did not claim a run, the
        result is not a dict, its outcome is not cacheable, or its inputs
        cannot be dated or changed during the run.
    """
    if claim.fingerprint is None or not isinstance(result, dict):
        return None
    outcome = result.get("outcome")
    if not isinstance(outcome, dict) or not outcome.get("status"):
        # The floor ``_format_result`` gives a result that carries no outcome.
        outcome = _outcome.default_outcome(tool_name, result)
    if not _outcome.is_cacheable(outcome):
        return None
    override = claim.override
    workspace = None
    if _dated_by_workspace(override):
        if claim.start_stamp is None:
            return None
        workspace = await asyncio.to_thread(_stamp_or_none, ctx)
        if workspace is None or _moved(claim.start_stamp, workspace):
            return None
    noted = None
    if override is not None:
        noted = progress.stamp_of(call_id)
        # Noted versus finish: what the body read must still hold now.
        if noted is None or not await _judged(
            functools.partial(override.is_fresh, noted)
        ):
            return None
    stamp = (workspace, noted)
    try:
        kept = copy.deepcopy(result)
    except Exception:
        logger.warning(
            "[RECOVERY] %s %s: its result could not be copied; not kept",
            tool_name,
            call_id,
            exc_info=True,
        )
        return None
    return Kept(
        result=kept,
        stamp=stamp,
        size=_size_of(kept),
        owner=_owner(call_id, claim.protocol),
    )


def finish(tool_name: str, call_id: str, claim: Claim, kept: Kept | None) -> None:
    """Finish a call's record ``done``, naming its run or keeping its result.

    A recovered call's record names the run it came from in
    ``extra.recovered_from`` and keeps no result. A run that kept one logs
    the store's total bytes at DEBUG, since the store has no size cap.

    Args:
        tool_name: The tool's name.
        call_id: The call's id.
        claim: The call's claim.
        kept: What :func:`keep` returned.
    """
    if claim.recovered_from is not None:
        progress.finish(call_id, "done", extra={"recovered_from": claim.recovered_from})
        return
    if kept is not None:
        progress.keep_result(
            call_id, kept.result, stamp=kept.stamp, size=kept.size, owner=kept.owner
        )
    progress.finish(call_id, "done")
    if kept is not None:
        total, count = progress.stored_bytes()
        logger.debug(
            "[RECOVERY] %s %s kept its result (%d bytes); the store holds %d "
            "bytes in %d results",
            tool_name,
            call_id,
            kept.size,
            total,
            count,
        )


def row_fields(claim: Claim) -> dict:
    """Return the fields a call's ``call_end`` row gains from recovery.

    Args:
        claim: The call's claim.

    Returns:
        ``{"recovered_from": <call_id>}`` for a recovered call, else ``{}``.
    """
    if claim.recovered_from is None:
        return {}
    return {"recovered_from": claim.recovered_from}


def lost_message(
    message: str,
    *,
    recoverable: bool,
    retention: float,
    experiment: str | None = None,
) -> str:
    """Return a lost-in-flight message, with the retry clause when a retry recovers.

    Args:
        message: The message, ending with a period.
        recoverable: Whether a retry recovers: the tool is covered
            and ``progress_retention`` is above 0, since a retention of 0
            turns recovery off.
        retention: ``progress_retention``, in seconds.
        experiment: Where the experiment that the call started writes, for a
            tool that starts one and never recovers.

    Returns:
        *message* unchanged, with its final period replaced by the clause, or
        with the sentence that names the experiment's folder.
    """
    if experiment is not None:
        return f"{message} {_LOOK_FIRST.format(experiment=experiment)}"
    if not recoverable:
        return message
    return message.removesuffix(".") + _RETRY_CLAUSE.format(retention=retention)


def ended_message(tool: str, elapsed_s: float, *, experiment: str | None = None) -> str:
    """Return the message of a call whose server ended before it answered.

    No run is left that a retry could be answered from.

    Args:
        tool: The tool's name.
        elapsed_s: Seconds from the send to the loss.
        experiment: Keyword-only. Where the experiment that the call started
            writes. It outlives its server, to clean up after an orderly end
            and to go on by itself after a crash, so a retry could start a
            second one beside it.

    Returns:
        When it ended, and what a retry does or must wait for.
    """
    again = (
        "the experiment it started may still run or be stopping. "
        + _LOOK_FIRST.format(experiment=experiment)
        if experiment is not None
        else "the same call again runs it from the start."
    )
    return (
        f"The Ivy engine ended {round(elapsed_s)} s into {tool}, so this call has no "
        f"result; {again}"
    )


def _fingerprint(body: Callable, call: dict) -> str | None:
    """Return a call's fingerprint, or None for a call that is never recovered."""
    override = _overrides.get(body)
    try:
        if override is not None and override.fingerprint is not None:
            return override.fingerprint(call)
        same = {name: value for name, value in call.items() if name != "timeout"}
        return json.dumps(same, sort_keys=True, default=str)
    except Exception:
        logger.warning(
            "[RECOVERY] a call's fingerprint could not be taken; it runs",
            exc_info=True,
        )
        return None


def _dated_by_workspace(override: _Override | None) -> bool:
    """Whether the workspace stamp dates a tool's kept result."""
    return override is None or override.workspace


async def _is_fresh(override: _Override | None, stamp: Any, ctx: Any) -> bool:
    """Whether a kept result's inputs are unchanged, judged off the event loop.

    *stamp* is ``(workspace stamp, noted stamp)``, as :func:`keep` stored it.
    """
    workspace, noted = stamp

    def check() -> bool:
        if _dated_by_workspace(override) and (
            workspace is None or _stamp_or_none(ctx) != workspace
        ):
            return False
        return override is None or override.is_fresh(noted)

    return await _judged(check)


async def _judged(check: Callable[[], bool]) -> bool:
    """Run a freshness *check* off the event loop; one that raises says stale."""
    try:
        return await asyncio.to_thread(check)
    except Exception:
        logger.warning(
            "[RECOVERY] a kept result's freshness could not be judged; the call "
            "runs",
            exc_info=True,
        )
        return False


async def _wait_for(record_id: str, deadline: float) -> None:
    """Wait until *record_id* finishes or leaves the table.

    Raises:
        JoinTimeout: *deadline* (monotonic) passed first.
    """
    while True:
        view = progress.get(record_id)
        if view is None or view["phase"] in FINISHED_PHASES:
            return
        left = deadline - time.monotonic()
        if left <= 0:
            raise JoinTimeout(record_id)
        await asyncio.sleep(min(JOIN_POLL_S, left))


def _moved(start: tuple, finish: tuple) -> bool:
    """Whether something a run read moved between its start and its finish.

    The root, the selection, the files and manifests, the build generations'
    counters and the deep-index run: any of them moving
    means the run may have read what was replaced, so it keeps nothing. A
    context's ``held`` flags are left out, since a cold run's own first build
    flips them; they still date the kept stamp.
    """
    return (
        start[:3] != finish[:3]
        or start[3].counters != finish[3].counters
        or start[4] != finish[4]
    )


def _stamp_or_none(ctx: Any) -> tuple | None:
    """The workspace stamp, or None when it cannot be taken (logged)."""
    try:
        return workspace_stamp(ctx)
    except Exception:
        logger.warning(
            "[RECOVERY] the workspace could not be dated; nothing is recovered "
            "from this call",
            exc_info=True,
        )
        return None


def workspace_stamp(ctx: Any) -> tuple | None:
    """Return what a kept answer of a tool judged by the workspace is dated by.

    Args:
        ctx: The tool context.

    Returns:
        ``(root, selected layers, files digest, build generations, deep
        index)``: the digest is over each ``.ivy`` file's path, modification
        time, size and permissions, those that the active workspace leaves out
        included, then each
        requirement manifest's (:func:`_manifests`), then the path and the
        permissions alone of each folder searched for one, but for the engine's own
        output folders while they can be listed; the deep index
        is a Language Server's run of it (its number, whether it is open, and
        how many files it has read and attempted), the build of its
        requirement graph, or None for a context that has none. None when the
        context cannot tell its build generations.
    """
    # The package loads this module before any tool module.
    from ivy_lsp.mcp.tools._helpers import excluded_folders, unnarrowed

    generations_of = getattr(ctx, "build_generations", None)
    generations = generations_of() if generations_of is not None else None
    if generations is None:
        return None
    window_of = getattr(ctx, "get_deep_index_window", None)
    window = window_of() if window_of is not None else None
    deep_index = None
    if window is not None:
        deep_index = (window.run, window.open, window.reread, len(window.attempted))
    root = getattr(ctx, "root", "") or ""
    # A tool looks at files that the active workspace leaves out too: an include
    # reaches them, and a warning counts them.
    files = tuple(sorted(unnarrowed(ctx).find_ivy_files(root)))
    digest = hashlib.sha256()
    manifests, folders = _manifests(root, files, excluded_folders(ctx))
    for path in (*files, *manifests):
        full = path if os.path.isabs(path) else os.path.join(root, path)
        try:
            stat = os.stat(full)
        except OSError:
            digest.update(f"{path}\0gone\n".encode())
            continue
        digest.update(
            f"{path}\0{stat.st_mtime_ns}\0{stat.st_size}\0{stat.st_mode}\n".encode()
        )
    for path, state in sorted(folders.items()):
        if _is_listed_output_folder(root, path):
            continue
        # Not its time, which moves with every file written beside the lists.
        mode = "gone" if state is None else state.st_mode
        digest.update(f"{path}\0{mode}\n".encode())
    layers = tuple(selection_summary(getattr(ctx, "active_workspace", None))["layers"])
    return (root, layers, digest.hexdigest(), generations, deep_index)


def _is_listed_output_folder(root: str, folder: str) -> bool:
    """Whether a searched folder is one the engine writes in, and can be listed.

    A call that keeps its whole output makes a ``.panther-ivy``, and a model build
    makes the ``.ivy-index`` of a protocol that has none. Neither changes what an answer
    says, and a requirement manifest in one dates an answer by its own file.
    """
    # The package loads this module before any tool module.
    from ivy_lsp.mcp.tools.verification_cache import INDEX_DIR_NAME
    from ivy_lsp.mcp.tools.workflow_state import _STATE_DIR

    names = os.path.relpath(folder, root).split(os.sep)
    return (INDEX_DIR_NAME in names or _STATE_DIR in names) and os.access(
        folder, os.R_OK | os.X_OK
    )


@dataclass(frozen=True)
class _ManifestSearch:
    """What the last search of a root for requirement manifests found."""

    found_for: tuple  # the ``.ivy`` files and the excluded folders it was made for
    manifests: list[str]
    #: Each folder searched, with its modification time; None for one that changed
    #: while the search ran, which may have missed what came.
    folder_times: dict[str, int | None]


_search_by_root: dict[str, _ManifestSearch] = {}
_search_lock = threading.Lock()


def _folder_states(paths: Iterable[str]) -> dict[str, os.stat_result | None]:
    """Return each folder's state on the disk, None for one that is gone."""
    states: dict[str, os.stat_result | None] = {}
    for path in paths:
        try:
            states[path] = os.stat(path)
        except OSError:
            states[path] = None
    return states


def _manifests(
    root: str, ivy_files: tuple[str, ...], excluded: tuple[str, ...]
) -> tuple[list[str], dict[str, os.stat_result | None]]:
    """Return a root's requirement manifests, found anew when one may have come.

    The manifests are found with
    :func:`~ivy_lsp.core.semantic.rfc_annotations.find_manifests` (its walk and
    its ``*_requirements.yaml`` rule) when the ``.ivy`` list or the excluded
    folders read for *root* differ from those they were last found for, or when a
    folder searched then has another modification time, which a file that comes or
    goes in it changes. They are only stat-checked by each stamp otherwise.
    On a file system that keeps a folder's time in whole seconds, a manifest that
    comes after a search, in the same second as the folder's last change before it,
    is not seen until the folder changes again. The include resolver's look at the
    folders of the ``.ivy`` files has the same limit.
    A search that meets a folder it cannot list is not kept: they are found anew
    for each stamp, so an answer given without it stands for no call made once it
    is opened.

    Args:
        root: The workspace root; ``""`` has no manifests.
        ivy_files: The sorted ``.ivy`` list this stamp read.
        excluded: The folders the project excludes, where no manifest is read.

    Returns:
        The manifests' absolute paths, sorted, then those of the folders that
        could not be listed; and the state of each folder that was.
    """
    if not root:
        return [], {}
    with _search_lock:
        last = _search_by_root.get(root)
    found_for = (ivy_files, excluded)
    if last is not None and last.found_for == found_for:
        states = _folder_states(last.folder_times)
        if all(
            state is not None and state.st_mtime_ns == last.folder_times[path]
            for path, state in states.items()
        ):
            return last.manifests, states
    unread: list[OSError] = []
    searched: list[str] = []
    started = time.time_ns()
    paths = find_manifests(
        root, exclude_paths=excluded, unread=unread, searched=searched
    )
    states = _folder_states(searched)
    if unread:
        return paths + [exc.filename for exc in unread], states
    times = {
        path: state.st_mtime_ns if state and state.st_mtime_ns < started else None
        for path, state in states.items()
    }
    with _search_lock:
        _search_by_root[root] = _ManifestSearch(found_for, paths, times)
    return paths, states


def _size_of(result: dict) -> int:
    """A kept result's size in bytes, as JSON (its ``repr`` when not JSON)."""
    try:
        return len(json.dumps(result, default=str).encode("utf-8"))
    except (TypeError, ValueError):
        return len(repr(result).encode("utf-8"))
