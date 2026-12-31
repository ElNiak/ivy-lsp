"""The progress registry: one table of the calls and jobs this process runs.

Every record, a call's or a job's, has one shape, ``{id, kind, name,
phase, detail, started, elapsed, budget, extra, result}``, and one closed phase
set across kinds. A ``call`` record is keyed by the call's ``call_id``, the one
id ``safe_tool`` mints at its top and shares with the delegation rows, the call
rows, the heartbeat and the ``_meta`` a delegator sends; a ``job`` record by a
stable id its owner names. Free text goes in ``detail``, never in ``phase``.

It lives in ``infra/`` so that ``core/`` and ``infra/`` code can register into
it without importing the tool runner.

Kept in memory only, nothing written at startup: a finished record is
listed and read back for ``progress_retention`` seconds, and dropped after
that, but never inside the closed-stream filter's 5 s tail; an
unfinished one is never dropped.

A call record's ``result`` slot is the last completed result of its call: a
call that will keep its result claims the call's fingerprint
(:meth:`ProgressRegistry.claim`), keeps the result with its freshness stamp
(:meth:`ProgressRegistry.keep_result`), and a repeat call reads it back
(:meth:`ProgressRegistry.stored_run`). One slot per tool and fingerprint,
dropped with its record; no size cap.
"""

from __future__ import annotations

import threading
import time
from datetime import datetime, timezone
from typing import Any, Callable

from ivy_lsp.infra.config import get_config
from ivy_lsp.infra.observability import get_logger
from ivy_lsp.infra.observability.core import get_call_id

logger = get_logger(__name__)

#: Every phase a record of any kind can be in, in the order a record moves.
PHASES = ("queued", "staging", "running", "reporting", "done", "failed", "cancelled")

#: The phases that end a record: :meth:`ProgressRegistry.finish` takes these.
FINISHED_PHASES = frozenset({"done", "failed", "cancelled"})

#: The phases :meth:`ProgressRegistry.begin` and :meth:`ProgressRegistry.update`
#: take.
_UNFINISHED_PHASES = tuple(phase for phase in PHASES if phase not in FINISHED_PHASES)

#: The record kinds: a tool call, or a job a component runs.
KINDS = ("call", "job")

#: Seconds a completed call stays visible after it returned. A session crash
#: inside this window may have eaten that call's reply, so the sidecar's
#: closed-stream filter keeps the SDK's ERROR and names the call. A code
#: constant, not a config key: it is a fact about how late a closed stream can
#: still take a reply with it, not a tunable.
_COMPLETED_TAIL_S: float = 5.0

#: ``update``'s and ``finish``'s marker for "leave ``detail`` as it is", so that
#: ``detail=None`` clears it.
_UNCHANGED: Any = object()

#: What a record's ``detail`` may hold: text, nothing, or a zero-argument
#: callable read when a view is taken (a queue position computed on read).
Detail = str | None | Callable[[], str | None]


def _check_phase(phase: str, allowed: frozenset[str] | tuple[str, ...]) -> None:
    """Refuse *phase* unless it is in *allowed*.

    Args:
        phase: The phase a caller passed.
        allowed: The phases this method takes.

    Raises:
        ValueError: *phase* is not in *allowed*; the message names both.
    """
    if phase not in allowed:
        named = [known for known in PHASES if known in allowed]
        raise ValueError(f"phase {phase!r} is not one of {named}")


class ProgressRegistry:
    """The calls and jobs this process runs, and the ones that finished lately.

    Guarded by a ``threading.RLock``, not an asyncio one: the sidecar runs tools
    on its own event loop in a daemon thread, and a logging filter reads it on
    whichever thread logged. It is reentrant because Python can collect a call
    that nothing waits for any more on a thread that holds the lock, and that call
    then finishes its record. A finish can also drop old records, so every walk
    over them goes over a list made first.

    A record is begun, updated while unfinished, and finished once. A second
    :meth:`finish`, and an :meth:`update` of a finished record, are ignored:
    the first outcome stands, so a runner's ``finally`` can finish whatever is
    still open without asking first. An id the registry does not hold is
    ignored by both, so a component never raises for want of a record.

    Each :meth:`begin` returns a token, unique within the registry. An
    :meth:`update` or :meth:`finish` that passes a token other than the
    current record's is ignored: a job id reused by a newer submission (a
    ``compile:<file>`` job, say) is replaced, and the superseded run's late
    outcome must never touch the newer record.

    A record begun with ``run_clock`` keeps two clocks, as a queued job does:
    its wait counts from :meth:`begin`, and its run from its first
    ``running``. Until that first ``running`` it has no countdown; at it, the
    registry stamps the run clock and keeps the wait in ``extra["queued_s"]``;
    from then on its elapsed time and its budget count from the stamp, through
    any later return to ``queued``. Every other record counts both from
    :meth:`begin`.
    """

    def __init__(self) -> None:
        """Start with no records."""
        self._lock = threading.RLock()
        self._records: dict[str, dict[str, Any]] = {}
        self._last_token = 0

    def begin(
        self,
        record_id: str,
        kind: str,
        name: str,
        *,
        phase: str = "running",
        detail: Detail = None,
        budget: float | None = None,
        extra: dict | None = None,
        run_clock: bool = False,
    ) -> int:
        """Create the record of *record_id*, replacing any earlier one.

        Args:
            record_id: A call's ``call_id`` or a job's stable id.
            kind: ``call`` or ``job``.
            name: The tool's or the job's name.
            phase: An unfinished phase.
            detail: Free text, None, or a callable read at view time.
            budget: The seconds the work may take, or None.
            extra: Fields a reader keys on (a call's arguments and caller).
            run_clock: Count the elapsed time and the budget from the
                record's first ``running`` (this begin, when *phase* is
                ``running``), as the class docstring says; False counts
                both from this begin.

        Returns:
            This record's token, for an :meth:`update` or :meth:`finish` that
            must reach this record and never one that replaces it.

        Raises:
            ValueError: *kind* is not in :data:`KINDS`, or *phase* is not an
                unfinished phase.
        """
        if kind not in KINDS:
            raise ValueError(f"kind {kind!r} is not one of {list(KINDS)}")
        _check_phase(phase, PHASES)
        _check_phase(phase, _UNFINISHED_PHASES)
        retention = get_config().progress_retention
        with self._lock:
            now = time.monotonic()
            self._prune_locked(now, retention)
            self._last_token += 1
            record = {
                "token": self._last_token,
                "id": record_id,
                "kind": kind,
                "name": name,
                "phase": phase,
                "detail": detail,
                "started": now,
                "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "finished": None,
                "finished_at": None,
                "budget": budget,
                "extra": dict(extra or {}),
                "result": None,
                "run_clock": run_clock,
                "run_started": None,
                "fingerprint": None,
                "stamp": None,
                "size": 0,
                "owner": None,
            }
            if phase == "running":
                _stamp_run_locked(record, now)
            self._records[record_id] = record
            return self._last_token

    def update(
        self,
        record_id: str,
        *,
        phase: str = _UNCHANGED,
        detail: Detail = _UNCHANGED,
        extra: dict | None = None,
        token: int | None = None,
    ) -> None:
        """Move an unfinished record on.

        Args:
            record_id: The record's id; an unknown or finished one is ignored.
            phase: An unfinished phase, or omitted to keep the current one.
            detail: The new detail (None clears it), or omitted to keep it.
            extra: Fields merged into the record's ``extra``.
            token: The token :meth:`begin` returned, or None to update
                whichever record holds the id; another record's token is
                ignored.

        Raises:
            ValueError: *phase* is not an unfinished phase.
        """
        if phase is not _UNCHANGED:
            _check_phase(phase, PHASES)
            _check_phase(phase, _UNFINISHED_PHASES)
        retention = get_config().progress_retention
        with self._lock:
            now = time.monotonic()
            self._prune_locked(now, retention)
            record = self._open_locked(record_id, token)
            if record is None:
                return
            if phase is not _UNCHANGED:
                record["phase"] = phase
                if phase == "running":
                    _stamp_run_locked(record, now)
            if detail is not _UNCHANGED:
                record["detail"] = detail
            if extra:
                record["extra"].update(extra)

    def finish(
        self,
        record_id: str,
        phase: str,
        *,
        detail: Detail = _UNCHANGED,
        extra: dict | None = None,
        token: int | None = None,
    ) -> None:
        """End a record with *phase* and stamp when it finished.

        A record that claimed its call keeps the result :meth:`keep_result`
        kept only when it finishes ``done``, and then the result of every
        other record of its name and fingerprint is dropped: one slot per call.
        Any other finish drops it.

        Args:
            record_id: The record's id; an unknown or finished one is ignored.
            phase: ``done``, ``failed`` or ``cancelled``.
            detail: The final detail (None clears it), or omitted to keep it.
            extra: Fields merged into the record's ``extra``.
            token: The token :meth:`begin` returned, or None to finish
                whichever record holds the id; another record's token is
                ignored, so a superseded run's late outcome never ends the
                record that replaced it.

        Raises:
            ValueError: *phase* is not in :data:`FINISHED_PHASES`.
        """
        _check_phase(phase, PHASES)
        _check_phase(phase, FINISHED_PHASES)
        retention = get_config().progress_retention
        with self._lock:
            now = time.monotonic()
            self._prune_locked(now, retention)
            record = self._open_locked(record_id, token)
            if record is None:
                return
            record["phase"] = phase
            record["finished"] = now
            record["finished_at"] = datetime.now(timezone.utc).isoformat(
                timespec="seconds"
            )
            if detail is not _UNCHANGED:
                record["detail"] = detail
            if extra:
                record["extra"].update(extra)
            if record["fingerprint"] is None:
                return
            if phase != "done":
                # Only a run that answered is a run a repeat call reads back.
                _drop_kept(record)
            elif record["result"] is not None:
                for other in list(self._records.values()):
                    if other is not record and _same_call(other, record):
                        _drop_kept(other)

    def get(self, record_id: str) -> dict | None:
        """Return the poll view of *record_id*, or None when it is not held.

        Args:
            record_id: The record's id.

        Returns:
            The view :meth:`records` returns for it, or None.
        """
        views = self.records(record_id)
        return views[0] if views else None

    def records(self, record_id: str | None = None) -> list[dict]:
        """Return the poll view of every record, or of one, sorted by start.

        A view is ``{id, kind, name, phase, detail, started_at, elapsed_s,
        budget_s, budget_remaining_s, extra}``. ``elapsed_s`` runs to the
        finish, or to now for an unfinished record, from the begin or, for a
        run-clock record that has run, from its first ``running``;
        ``budget_remaining_s`` is set for an unfinished record with a budget
        only, and for a run-clock record only once it has run. Seconds are
        rounded to 0.1. A view never carries the record's kept result, which
        only a repeat call reads back (:meth:`stored_run`).

        A callable ``detail`` is called here, outside the lock; one that raises
        is logged at WARNING and read as None.

        Args:
            record_id: One record's id, or None for every record.

        Returns:
            The views, earliest start first.
        """
        retention = get_config().progress_retention
        with self._lock:
            now = time.monotonic()
            self._prune_locked(now, retention)
            if record_id is None:
                held = list(self._records.values())
            else:
                held = [self._records[record_id]] if record_id in self._records else []
            copies = [
                {**record, "extra": dict(record["extra"])}
                for record in sorted(held, key=lambda r: r["started"])
                if _within(record, now, retention)
            ]
        return [self._view(record, now) for record in copies]

    def claim(self, record_id: str, fingerprint: str) -> str | None:
        """Make an unfinished call record the run of its call, unless one already is.

        A call is its record's name and *fingerprint*. Atomic: of two identical
        calls arriving together, one runs and the other waits on it.

        Args:
            record_id: The calling record's id.
            fingerprint: The call's fingerprint.

        Returns:
            The id of another unfinished record of the same call, which the
            caller waits on; None once *record_id* holds the fingerprint, and
            for an id that is not an unfinished record.
        """
        retention = get_config().progress_retention
        with self._lock:
            self._prune_locked(time.monotonic(), retention)
            record = self._open_locked(record_id, None)
            if record is None:
                return None
            for other in sorted(self._records.values(), key=lambda r: r["started"]):
                if (
                    other is not record
                    and other["finished"] is None
                    and other["name"] == record["name"]
                    and other["fingerprint"] == fingerprint
                ):
                    return other["id"]
            record["fingerprint"] = fingerprint
            return None

    def set_stamp(self, record_id: str, stamp: Any) -> None:
        """Set the freshness stamp an unfinished record's result will be kept with.

        Args:
            record_id: The record's id; an unknown or finished one is ignored.
            stamp: What the result's freshness is judged by.
        """
        retention = get_config().progress_retention
        with self._lock:
            self._prune_locked(time.monotonic(), retention)
            record = self._open_locked(record_id, None)
            if record is not None:
                record["stamp"] = stamp

    def stamp_of(self, record_id: str) -> Any:
        """Return a record's freshness stamp, or None.

        Args:
            record_id: The record's id.

        Returns:
            The stamp :meth:`set_stamp` or :meth:`keep_result` set, or None.
        """
        retention = get_config().progress_retention
        with self._lock:
            self._prune_locked(time.monotonic(), retention)
            record = self._records.get(record_id)
            return None if record is None else record["stamp"]

    def keep_result(
        self, record_id: str, result: Any, *, stamp: Any, size: int, owner: Any = None
    ) -> None:
        """Keep the result of an unfinished record that claimed its call.

        Read back by :meth:`stored_run` once the record finishes ``done``.

        Args:
            record_id: The record's id; one that is unknown, finished or holds
                no fingerprint is ignored.
            result: The result to keep.
            stamp: What its freshness is judged by.
            size: Its size in bytes, which :meth:`stored_bytes` sums.
            owner: Whom the run's own rows belong to (its caller's session and
                the call's protocol), which a repeat call compares with its own.
        """
        retention = get_config().progress_retention
        with self._lock:
            self._prune_locked(time.monotonic(), retention)
            record = self._open_locked(record_id, None)
            if record is None or record["fingerprint"] is None:
                return
            record["result"] = result
            record["stamp"] = stamp
            record["size"] = size
            record["owner"] = owner

    def stored_run(self, name: str, fingerprint: str) -> dict | None:
        """Return the newest finished run of a call that kept its result, or None.

        Args:
            name: The tool's name.
            fingerprint: The call's fingerprint.

        Returns:
            ``{"id", "result", "stamp", "finished_at", "owner"}`` of the newest
            ``done`` record of the call holding a result, or None. The result
            is the kept object itself: a reader copies it before changing it.
        """
        retention = get_config().progress_retention
        with self._lock:
            now = time.monotonic()
            self._prune_locked(now, retention)
            runs = [
                record
                for record in list(self._records.values())
                if record["phase"] == "done"
                and record["result"] is not None
                and record["name"] == name
                and record["fingerprint"] == fingerprint
                and _within(record, now, retention)
            ]
            if not runs:
                return None
            run = max(runs, key=lambda r: r["finished"])
            return {
                "id": run["id"],
                "result": run["result"],
                "stamp": run["stamp"],
                "finished_at": run["finished_at"],
                "owner": run["owner"],
            }

    def stored_bytes(self) -> tuple[int, int]:
        """Return the bytes the kept results of claimed calls hold, and their count.

        Returns:
            ``(bytes, results)`` over every record holding a fingerprint and a
            result.
        """
        retention = get_config().progress_retention
        with self._lock:
            self._prune_locked(time.monotonic(), retention)
            kept = [
                record["size"]
                for record in list(self._records.values())
                if record["fingerprint"] is not None and record["result"] is not None
            ]
        return sum(kept), len(kept)

    def snapshot(
        self,
    ) -> tuple[list[tuple[str, float, str]], list[tuple[str, float, str]]]:
        """Return the running calls and the calls in the completed tail.

        The closed-stream filter's contract, over ``call`` records only. Tail
        membership is decided by the finish's age against
        ``_COMPLETED_TAIL_S``, never by the record still being present: finished
        records are kept for ``progress_retention`` seconds, and that must not
        widen the window the closed-stream filter reports on, nor narrow it: a
        record finished inside the tail is held for it however short the
        retention.

        Returns:
            ``(running, tail)``. ``running`` holds ``(name, elapsed_s, id)``
            per unfinished call; ``tail`` holds ``(name, finished_ago_s, id)``
            per call finished within ``_COMPLETED_TAIL_S``. Seconds are rounded
            to 0.1; membership uses the unrounded age.
        """
        retention = get_config().progress_retention
        with self._lock:
            now = time.monotonic()
            self._prune_locked(now, retention)
            running = []
            tail = []
            for record in list(self._records.values()):
                if record["kind"] != "call":
                    continue
                if record["finished"] is None:
                    elapsed = round(now - record["started"], 1)
                    running.append((record["name"], elapsed, record["id"]))
                elif now - record["finished"] <= _COMPLETED_TAIL_S:
                    ago = round(now - record["finished"], 1)
                    tail.append((record["name"], ago, record["id"]))
        return running, tail

    def clear(self) -> None:
        """Forget every record, unfinished or finished."""
        with self._lock:
            self._records.clear()

    def _open_locked(self, record_id: str, token: int | None) -> dict | None:
        """The unfinished record of *record_id* a caller may change, or None.

        None for an id not held, a finished record, or a *token* other than
        the record's. Caller holds the lock.
        """
        record = self._records.get(record_id)
        if record is None or record["finished"] is not None:
            return None
        if token is not None and token != record["token"]:
            return None
        return record

    def _prune_locked(self, now: float, retention: float) -> None:
        """Drop finished records older than *retention*. Caller holds the lock.

        Never one finished within ``_COMPLETED_TAIL_S``: the closed-stream
        filter's tail is decided by completion age, never by presence, however
        short the retention. Such a record past the retention is held
        for the tail only; no view lists it and no repeat call reads it back.
        """
        kept_for = max(retention, _COMPLETED_TAIL_S)
        stale = [
            record["id"]
            for record in list(self._records.values())
            if record["finished"] is not None and now - record["finished"] > kept_for
        ]
        for record_id in stale:
            self._records.pop(record_id, None)

    @staticmethod
    def _view(record: dict, now: float) -> dict:
        """Render a copied record as its poll view, reading a callable detail."""
        end = record["finished"] if record["finished"] is not None else now
        run_started = record["run_started"]
        elapsed = end - (run_started if run_started is not None else record["started"])
        budget = record["budget"]
        # A run-clock record has no countdown until its first running.
        counting = not record["run_clock"] or run_started is not None
        remaining = None
        if budget is not None and record["finished"] is None and counting:
            remaining = round(max(0.0, budget - elapsed), 1)
        return {
            "id": record["id"],
            "kind": record["kind"],
            "name": record["name"],
            "phase": record["phase"],
            "detail": _read_detail(record),
            "started_at": record["started_at"],
            "elapsed_s": round(elapsed, 1),
            "budget_s": budget,
            "budget_remaining_s": remaining,
            "extra": record["extra"],
        }


def _within(record: dict, now: float, retention: float) -> bool:
    """Whether a record is unfinished, or finished within *retention* of *now*."""
    return record["finished"] is None or now - record["finished"] <= retention


def _same_call(record: dict, other: dict) -> bool:
    """Whether two records claimed the same call: one name, one fingerprint."""
    return (
        record["fingerprint"] is not None
        and record["fingerprint"] == other["fingerprint"]
        and record["name"] == other["name"]
    )


def _drop_kept(record: dict) -> None:
    """Drop a claimed record's kept result and stamp. The caller holds the lock."""
    record["result"] = None
    record["stamp"] = None
    record["size"] = 0
    record["owner"] = None


def _stamp_run_locked(record: dict, now: float) -> None:
    """Start a run-clock record's run clock at its first ``running``.

    Stores the wait since begin, one decimal, in ``extra["queued_s"]``. A
    record without the run clock, or one already stamped, is left as it is.
    The caller holds the registry's lock.
    """
    if record["run_clock"] and record["run_started"] is None:
        record["run_started"] = now
        record["extra"]["queued_s"] = round(now - record["started"], 1)


def _read_detail(record: dict) -> str | None:
    """Return a record's detail, calling it when it is a callable."""
    detail = record["detail"]
    if not callable(detail):
        return detail
    try:
        return detail()
    except Exception:
        logger.warning(
            "[PROGRESS] the detail of %s %s raised; read as none",
            record["kind"],
            record["id"],
            exc_info=True,
        )
        return None


#: This process's one table.
progress = ProgressRegistry()


def set_detail(text: Detail) -> None:
    """Set the detail of the record of the call this code runs in.

    The call is the one the observability call id names (``call_context``);
    outside any call, or for an id the registry does not hold, nothing
    happens, and no call id is created.

    The record is this process's: a body a delegator sent to a host writes
    the host's record of the call, never the delegator's, so the delegator's
    heartbeat keeps the delegation's own detail. That absence is by
    construction, not a defect.

    Args:
        text: What the call is doing, such as ``isolate 3 of 16``; a
            zero-argument callable read when the record is viewed (a compile's
            queue position); or None to clear it.
    """
    call_id = get_call_id()
    if call_id is None:
        return
    progress.update(call_id, detail=text)


def render_line(view: dict) -> str:
    """Return the one human line for a record view.

    Args:
        view: A view from :meth:`ProgressRegistry.get` or
            :meth:`ProgressRegistry.records`.

    Returns:
        ``"<name> — <phase>: <detail>, <N>s elapsed"``, without
        ``": <detail>"`` when the detail is None.
    """
    head = f"{view['name']} — {view['phase']}"
    if view["detail"] is not None:
        head += f": {view['detail']}"
    return f"{head}, {view['elapsed_s']:.0f}s elapsed"
