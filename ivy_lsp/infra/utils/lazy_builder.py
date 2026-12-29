"""Reusable lazy-build utility: cooldown, a reporting deadline, one build at a time.

Encapsulates the pattern: "return a cached value, or build it once on first
access, with retry-cooldown on transient failure and permanent-failure
detection."  Used by ``McpServerState`` for both the SemanticModel and
RequirementGraph builders.

The builder owns the build thread.  A build's timeout is a *reporting
deadline*, never a kill: at the deadline callers are told "not ready" and one
WARNING is logged, the build runs on, and its result -- when it lands -- is
stored.  Because the build thread stores the result itself, nothing travels
through a caller's event loop, and a caller whose loop has closed (the MCP
pre-warm closes its private loop right after each stage) loses nothing.

A builder may also be given a *build gate*: a lock several builders share so
that one build of any of them runs at a time (the MCP server passes the
process-wide build lock).  A gated build that waits for the gate is *queued*:
it has no deadline clock and no generation yet.  Both start when its thread
acquires the gate, so waiting is never counted as building.

Each build is a ``job`` record in the progress registry, under the builder's
name: ``queued`` while a gated build waits for the
gate, its detail naming the holder it waits behind; ``running`` from
acquisition (a gate-less build from its request) and past its deadline, with
``deadline_passed`` in ``extra``; then ``done``, or ``failed`` with the error.
A gated build's elapsed time and budget count from acquisition, as its
deadline timer does, and its wait for the gate is kept in ``queued_s``.
A landing ``invalidate()`` superseded ends ``done``, marked ``superseded``.
"""

from __future__ import annotations

import asyncio
import logging
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Generic, Protocol, TypeVar

from ivy_lsp.infra.observability import get_logger
from ivy_lsp.infra.progress import progress

logger = get_logger(__name__)

T = TypeVar("T")

# How often a waiting coroutine looks at the build's wake event.  A poll rather than a
# callback into the caller's loop: a loop that closed while it waited must not make the
# build's thread log "exception calling callback".
_POLL_SECONDS = 0.01


class BuildGate(Protocol):
    """A lock several builders share so that one build of any of them runs at a time.

    A gated ``LazyAsyncBuilder`` takes it on its build thread, before
    ``build_fn``, and releases it when that thread ends.  The MCP server passes
    the process-wide build lock (``core.parsing.parser_session.ivy_build_gate``);
    this module never imports it.
    """

    def acquire(self, holder: str) -> None:
        """Block, with no timeout, until the gate is free; then hold it as *holder*."""

    def release(self) -> None:
        """Release the gate this thread acquired."""

    def holder(self) -> tuple[str, float] | None:
        """Return the holder as ``(label, held_seconds)``, or ``None`` if free."""


@dataclass
class _Build:
    """One build attempt: its generation, clock, deadline flag and wake event.

    ``queued_at`` is when the build was requested.  A gated build is *queued*
    until its thread acquires the gate: ``generation`` and ``started`` (the
    deadline clock) stay ``None`` until then.  A gate-less build stamps both
    when it is requested.  ``token`` is its job record's, from the request on.
    """

    queued_at: float
    budget: float | None
    token: int | None = None
    generation: int | None = None
    started: float | None = None
    wake: threading.Event = field(default_factory=threading.Event)
    deadline_passed: bool = False
    landed: bool = False
    timer: threading.Timer | None = None


class LazyAsyncBuilder(Generic[T]):
    """Lazy builder with cooldown, a reporting deadline, and one build at a time.

    Builds an object of type *T* on first access via a synchronous *build_fn*
    run on a daemon thread the builder owns, caches it, and returns the cached
    value on subsequent calls.  Handles:

    - **Fast path**: already-built value returned immediately.
    - **Cooldown retry**: after a transient failure, waits *retry_cooldown*
      seconds before retrying.
    - **Permanent failure**: if *permanent_failure_check* returns ``True``
      for an exception, the builder stops retrying.
    - **One build at a time**: concurrent callers see ``None`` (or wait
      briefly via ``get_or_wait``); a build is never started while another of
      the same builder runs, even one past its deadline or superseded.
    - **Reporting deadline**: after *timeout* seconds a WARNING is logged once
      per build and waiting callers get ``None``; the build is not cancelled
      and never counts as a failure.  A late result is stored and announced.
    - **Supersession**: ``invalidate()`` while a build runs discards that
      build's landing without touching any state.
    - **Build gate** (optional): with a *gate*, a requested build is
      *queued* -- busy, but with no clock and no generation -- until its
      thread acquires the gate.  At acquisition it stamps the current
      generation, starts its deadline clock and logs one INFO line naming the
      holder it waited behind.  ``get_status()`` reads ``"queued"`` meanwhile.
      Without a gate a build's clock and generation start when it is requested.
    - **Job record**: each build registers in the progress registry under
      :attr:`record_id`, as the module docstring says.
    """

    def __init__(
        self,
        build_fn: Callable[[], T | None],
        timeout: float | None = None,
        retry_cooldown: float = 30.0,
        permanent_failure_check: Callable[[Exception], bool] | None = None,
        name: str = "builder",
        *,
        subject: str | None = None,
        deadline_token: str = "",
        late_token: str = "",
        ready_token: str = "",
        failed_token: str = "",
        on_disk: bool = False,
        log: logging.Logger | None = None,
        gate: BuildGate | None = None,
        holder: str | None = None,
    ) -> None:
        """Initialise the lazy builder.

        Args:
            build_fn: Synchronous callable that produces the object.  It runs
                on the builder's own thread, never on the caller's loop.
            timeout: Reporting deadline in seconds for a build attempt
                (``None`` = no deadline).  Read when a build is requested;
                its clock starts then, or at gate acquisition with a *gate*.
            retry_cooldown: Seconds to wait before retrying after a
                transient failure.
            permanent_failure_check: Optional predicate; if it returns
                ``True`` for an exception, the builder marks the failure
                as permanent and stops retrying.
            name: Label for the build and deadline threads
                (``<name>-build`` / ``<name>-deadline``), and the id of the
                build's job record in the progress registry.
            subject: Human-readable noun used in log lines (default *name*).
            deadline_token: Bracketed token that prefixes the DEADLINE line.
            late_token: Token that prefixes the LATE line.
            ready_token: Token that prefixes the READY line of a late landing.
            failed_token: Token that prefixes the FAILED lines.
            on_disk: Whether a landed value is also written to disk by the
                build itself; only changes the wording of the LATE line and
                of the superseded warning.
            log: Logger the builder writes through (default: this module's).
            gate: Optional lock shared with other builders; each build's
                thread acquires it before ``build_fn`` and releases it when
                the thread ends.  ``None`` = no queue.
            holder: Label the build stamps on *gate* while holding it
                (default *name*).
        """
        self._build_fn = build_fn
        self._timeout = timeout
        self._retry_cooldown = retry_cooldown
        self._permanent_failure_check = permanent_failure_check
        self._name = name
        self._subject = subject or name
        self._deadline_token = deadline_token
        self._late_token = late_token
        self._ready_token = ready_token
        self._failed_token = failed_token
        self._stored_where = "memory and on disk" if on_disk else "memory"
        self._log = log or logger
        self._gate = gate
        self._holder = holder or name

        # Cached value
        self._value: T | None = None

        # Build state.  Mutated on the build thread, read from several event loops.
        self._lock = threading.Lock()
        self._building = False
        self._active: _Build | None = None
        self._generation = 0
        self._last_failure: float = 0.0
        self._last_error: str | None = None
        self._permanent_failed = False

    # --- value property (get/set for pre-population) ---

    @property
    def value(self) -> T | None:
        """Return the cached value, or ``None`` if not yet built."""
        return self._value

    @value.setter
    def value(self, obj: T | None) -> None:
        """Set (or clear) the cached value directly."""
        self._value = obj

    @property
    def record_id(self) -> str:
        """Return the id of this builder's job record: its name."""
        return self._name

    @property
    def generation(self) -> int:
        """Return the build generation: how many times ``invalidate()`` has run.

        A stored tool answer is dated by it: a newer
        generation means the value it read was dropped for a rebuild since.
        """
        with self._lock:
            return self._generation

    # --- Logging helper ---

    def _say(self, level: int, token: str, text: str, **kwargs) -> None:
        self._log.log(level, "%s", f"{token} {text}" if token else text, **kwargs)

    # --- Starting a build ---

    def _try_start(self) -> _Build | None:
        """Start a build if none is needed-and-blocked; return it, else ``None``.

        ``None`` means a value exists, the failure is permanent, a cooldown is
        running, or a build (queued, or running and possibly past its
        deadline) already exists.  A gate-less build's clock starts here; a
        gated build's thread starts it at acquisition.
        """
        with self._lock:
            if self._value is not None or self._permanent_failed or self._building:
                return None
            if self._last_failure and (
                time.monotonic() - self._last_failure < self._retry_cooldown
            ):
                return None
            build = _Build(queued_at=time.monotonic(), budget=self._timeout)
            gated = self._gate is not None
            # Begun before the builder marks itself building: a registry call
            # that raises leaves a builder that can build, never one that waits
            # forever on a build no thread runs.
            build.token = progress.begin(
                self._name,
                "job",
                self._name,
                phase="queued" if gated else "running",
                detail=self._queued_detail(build) if gated else None,
                budget=build.budget,
                # A gated build's deadline clock starts at acquisition, and so
                # does its record's; a gate-less one's starts here.
                run_clock=gated,
            )
            self._building = True
            self._active = build
            if self._gate is None:
                self._start_clock(build)
            threading.Thread(
                target=self._run,
                args=(build,),
                name=f"{self._name}-build",
                daemon=True,
            ).start()
            return build

    def _queued_detail(self, build: _Build) -> Callable[[], str]:
        """Return the detail of gated *build*'s record while it waits, read live.

        Read when the record is viewed, outside the registry's lock: the
        gate's holder now, and the seconds since *build* was requested.
        """
        gate = self._gate

        def detail() -> str:
            current = gate.holder() if gate is not None else None
            if current is None:
                return "waiting for the build lock"
            waited = int(time.monotonic() - build.queued_at)
            return f"behind {current[0]}, waited {waited} s"

        return detail

    def _start_clock(self, build: _Build) -> None:
        """Stamp *build*'s generation and clock, and start its deadline timer.

        Called with ``self._lock`` held: from ``_try_start`` for a gate-less
        build, at gate acquisition for a gated one (68 Q8).
        """
        build.generation = self._generation
        build.started = time.monotonic()
        if build.budget is not None:
            build.timer = threading.Timer(
                build.budget, self._on_deadline, args=(build,)
            )
            build.timer.name = f"{self._name}-deadline"
            build.timer.daemon = True
            build.timer.start()

    def _on_acquired(
        self, build: _Build, behind: tuple[str, float] | None, waited: float
    ) -> None:
        """Start a gated *build*'s clock at acquisition and log the acquisition line.

        Args:
            build: The build whose thread has just acquired the gate.
            behind: The gate's holder as sampled just before the thread
                blocked on it, ``None`` when nobody held it.
            waited: Seconds the thread spent blocked on the gate.
        """
        with self._lock:
            self._start_clock(build)
            progress.update(self._name, phase="running", detail=None, token=build.token)
            if behind is not None:
                after = f"after waiting {waited:.1f} s behind {behind[0]}"
            else:
                after = f"after waiting {waited:.1f} s (no other build held it)"
            if build.budget is not None:
                clock = f"its {build.budget:g} s reporting deadline starts now"
            else:
                clock = "it has no reporting deadline"
            # Logged under the lock that started the timer: it always precedes DEADLINE.
            self._say(
                logging.INFO,
                "",
                f"{self._subject} build acquired the build lock {after}; {clock}",
            )

    def _on_deadline(self, build: _Build) -> None:
        """Log the deadline once for *build*, then wake its waiters."""
        with self._lock:
            if build.landed:
                return
            build.deadline_passed = True
            # A reporting deadline, never a kill: the record stays running.
            progress.update(
                self._name, extra={"deadline_passed": True}, token=build.token
            )
            # Logged under the lock on purpose: it is what makes "DEADLINE precedes
            # LATE" and "LATE iff DEADLINE" atomic against the landing, which takes the
            # same lock.
            self._say(
                logging.WARNING,
                self._deadline_token,
                f"{self._subject} build passed its {build.budget:g} s reporting "
                "deadline; still running",
            )
            build.wake.set()

    # --- The build thread ---

    def _run(self, build: _Build) -> None:
        """Build thread body: build, land, clear ``_building``, then wake waiters.

        With a gate, the thread first blocks on it (the build is queued), then
        starts the build's clock; it releases the gate only if it acquired it,
        after the landing and before ``_building`` clears.
        """
        gate = self._gate
        acquired = False
        try:
            if gate is not None:
                behind = gate.holder()
                blocked_at = time.monotonic()
                gate.acquire(self._holder)
                acquired = True
                self._on_acquired(build, behind, time.monotonic() - blocked_at)
            try:
                value = self._build_fn()
            except Exception as exc:
                # _land logs the failure at ERROR, or one superseded WARNING.
                self._log.debug("%s build function raised", self._subject, exc_info=exc)
                self._land(build, None, exc)
            else:
                self._land(build, value, None)
        finally:
            if build.timer is not None:
                build.timer.cancel()
            if acquired and gate is not None:
                gate.release()
            with self._lock:
                self._building = False
                self._active = None
            build.wake.set()
            # Ignored once the landing ended the record; ends the record of a
            # thread that stopped before it (the gate or the acquisition
            # raised). Last, so the builder's own state never waits on it.
            progress.finish(
                self._name,
                "failed",
                detail="the build thread ended before the build landed",
                token=build.token,
            )

    def _land(self, build: _Build, value: T | None, exc: Exception | None) -> None:
        """Apply a finished build's outcome, unless ``invalidate()`` superseded it."""
        # Only a build whose clock started reaches build_fn, hence its landing.
        assert build.started is not None and build.generation is not None
        with self._lock:
            build.landed = True
            if build.timer is not None:
                build.timer.cancel()
            elapsed = time.monotonic() - build.started
            if build.generation != self._generation:
                self._say(
                    logging.WARNING,
                    "",
                    f"{self._subject} build superseded by invalidate(); its landing "
                    f"at {elapsed:.0f} s was discarded (not stored in "
                    f"{self._stored_where.replace(' and ', ' or ')})",
                )
                progress.finish(
                    self._name,
                    "done",
                    detail="superseded by invalidate(); its result was not stored",
                    extra={"superseded": True},
                    token=build.token,
                )
                return
            if exc is not None:
                self._say(
                    logging.ERROR,
                    self._failed_token,
                    f"{self._subject} build raised: {exc}",
                    exc_info=exc,
                )
                # The builder's own state first, its record after: a registry
                # call that raises must not lose the failure or its cooldown.
                if self._permanent_failure_check and self._permanent_failure_check(exc):
                    self._permanent_failed = True
                    self._last_error = f"Permanent: {exc}"
                else:
                    self._last_failure = time.monotonic()
                    self._last_error = str(exc)
                progress.finish(
                    self._name,
                    "failed",
                    detail=str(exc) or type(exc).__name__,
                    token=build.token,
                )
            elif value is None:
                self._say(
                    logging.WARNING,
                    self._failed_token,
                    f"{self._subject} build finished with None",
                )
                self._last_failure = time.monotonic()
                self._last_error = "Build returned None (missing dependencies?)"
                progress.finish(
                    self._name,
                    "failed",
                    detail="build returned None",
                    token=build.token,
                )
            else:
                self._value = value
                progress.finish(self._name, "done", token=build.token)
                if build.deadline_passed:
                    # Under the lock for the same reason as DEADLINE (see _on_deadline).
                    self._say(
                        logging.WARNING,
                        self._late_token,
                        f"{self._subject} build landed at {elapsed:.0f} s "
                        f"({elapsed - (build.budget or 0.0):.0f} s past deadline); "
                        f"stored in {self._stored_where}",
                    )
                    self._say(
                        logging.INFO,
                        self._ready_token,
                        f"{self._subject} build landed",
                    )

    def is_current_build(self) -> bool:
        """Return whether the running build (if any) is still the current generation.

        Meant to be called only from inside a builder run (from ``build_fn``'s
        thread), to decide whether to write to disk or mutate shared state.
        With no build running it answers ``True``, and so it does for a queued
        build: it has no generation yet and adopts the current one when it
        acquires the gate (68 Q8).

        Returns:
            ``False`` only while a build runs that ``invalidate()`` superseded.
        """
        with self._lock:
            build = self._active
            return (
                build is None
                or build.generation is None
                or build.generation == self._generation
            )

    # --- Core async get ---

    async def get(self) -> T | None:
        """Return the cached value, or build it if needed.

        Starts a build and waits for it up to its reporting deadline -- with a
        gate, through its queue first, the deadline counting from acquisition.
        Returns ``None`` if the build fails, is on cooldown, another build of
        this builder is already queued or running, or the deadline passes
        first (the build is not cancelled).
        """
        if self._value is not None:
            return self._value
        build = self._try_start()
        if build is None:
            # Declined: the value may have landed in the gap, else "not ready".
            return self._value
        # Wakes on landing, or once the deadline timer has logged its line -- so
        # DEADLINE always precedes this return.  Nothing here touches the caller's loop
        # but sleep().
        while not build.wake.is_set():
            await asyncio.sleep(_POLL_SECONDS)
        return self._value

    async def wait_for_active(self) -> None:
        """Wait until the running build (if any) lands or its DEADLINE has been logged.

        The same event a starting :meth:`get` waits on, for a caller that found a
        build another caller started; a queued build is waited on through its
        queue.  Returns at once when no build runs.  Afterwards ``get_status()``
        reading ``"building"`` means the build passed its deadline.
        """
        with self._lock:
            build = self._active
        if build is None:
            return
        while not build.wake.is_set():
            await asyncio.sleep(_POLL_SECONDS)

    # --- get_or_wait: non-blocking variant ---

    async def get_or_wait(self, timeout: float = 5.0) -> T | None:
        """Return the value if ready, wait briefly if building, else start a build.

        Unlike :meth:`get`, this never waits for a full build.  If no build
        is queued or running it starts one on its thread and returns ``None``
        at once.  A queued build counts as busy.

        Args:
            timeout: Seconds to wait for a build that is already queued or running.

        Returns:
            The value, or ``None`` if it is still not ready.
        """
        if self._value is not None:
            return self._value

        if self._try_start() is not None:
            return None

        deadline = time.monotonic() + timeout
        while self._building and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
        return self._value  # may still be None

    # --- Status reporting ---

    def get_status(self) -> dict:
        """Return a status dict describing the current builder state.

        Returns a dict with key ``"state"`` being one of ``"ready"``,
        ``"queued"``, ``"building"``, ``"failed"``, or ``"not_built"``.
        A gated build waiting for the gate reads ``"queued"``, with
        ``"behind"`` (the gate's current holder label, read live; ``None``
        when nobody holds it) and ``"waited_s"`` (seconds since the build was
        requested, one decimal).  A build running past its deadline reads
        ``"building"``.  On failure, includes ``"error"`` and, unless the
        failure is permanent, ``"retry_in_seconds"``: the cooldown's remaining
        seconds rounded up, so it reads 0 only once the cooldown has passed and
        a build may start again.
        """
        if self._value is not None:
            return {"state": "ready"}
        with self._lock:
            building, build = self._building, self._active
            queued = build is not None and build.started is None
        if building:
            if queued and build is not None:
                current = self._gate.holder() if self._gate is not None else None
                return {
                    "state": "queued",
                    "behind": current[0] if current is not None else None,
                    "waited_s": round(time.monotonic() - build.queued_at, 1),
                }
            return {"state": "building"}
        if self._last_error:
            if self._permanent_failed:
                return {
                    "state": "failed",
                    "error": self._last_error,
                    "permanent": True,
                }
            elapsed = time.monotonic() - self._last_failure
            remaining = max(0, self._retry_cooldown - elapsed)
            return {
                "state": "failed",
                "error": self._last_error,
                "retry_in_seconds": math.ceil(remaining),
            }
        return {"state": "not_built"}

    def invalidate(self) -> None:
        """Clear the cached value so the next get() triggers a fresh build.

        A build running now is *superseded*: it keeps running (``_building``
        stays true, so no second build overlaps it) but its landing changes no
        state.  The next ``get()`` after it exits starts a fresh build.  A
        queued build is not superseded: it has read nothing yet, and it adopts
        the generation current when it acquires the gate (68 Q8).
        """
        with self._lock:
            self._value = None
            self._generation += 1
            self._last_failure = 0.0
            self._last_error = None
            self._permanent_failed = False
