"""Ivy runs and readiness: one run of one Ivy tool on one file.

An **Ivy run** opens the file through its staged copy (a compile, through a
compile folder mirroring it) and starts Ivy under the server's own
interpreter. Its output is parsed once, and each diagnostic keeps the file Ivy
named for it. **Readiness** is whether that interpreter can import the Ivy
module a run would start. A check, a compile or a model display that is not
ready starts nothing and says why; the public-action probe, an Ivy run too,
does not read readiness. ``CONTEXT.md`` holds both terms.

The interpreter is the one seam: :class:`Interpreter` answers whether a module
is importable and runs a command line. :class:`ServerInterpreter` is this
server's; tests pass a scripted one. Staging, compile folders and the Z3
directory stay with :mod:`ivy_lsp.core.verification`,
:mod:`ivy_lsp.core.compile_folder` and :mod:`ivy_lsp.core.environment`, which
own them.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
from dataclasses import dataclass
from itertools import dropwhile
from typing import Any, Callable, Protocol, Sequence, TypedDict

from ivy_lsp.core import public_action_probe
from ivy_lsp.core.compile_folder import prepare_compile_folder
from ivy_lsp.core.environment import detect_z3_dir, ivy_entry_importable
from ivy_lsp.core.verification import resolve_staging_path, staging_target_for
from ivy_lsp.infra.observability import LogCategory, get_logger, log_phase, timed_phase
from ivy_lsp.infra.utils.async_subprocess import ending_with_server, run_ivy_subprocess
from ivy_lsp.infra.utils.child_python import with_the_library_of_z3s_package
from ivy_lsp.infra.utils.ivy_output import (
    extract_error_summary,
    parse_check_results,
    parse_ivy_output,
)

log = get_logger(__name__)

# Lines of the probe's output (the result line excluded) kept in its result.
_PROBE_TAIL_LINES = 40

# One isolate's entry in an ``ok`` probe: exactly these keys.
_PROBE_ENTRY_KEYS = frozenset({"actions", "skipped", "skip_detail", "error", "crashed"})

# Each run's Ivy entry point: the module the interpreter must import, and the
# function its prelude calls. The probe has none: its prelude calls the engine's
# own module, which imports ``ivy.ivy_check``.
_ENTRIES: dict[str, tuple[str, str]] = {
    "check": ("ivy_check", "main"),
    "compile": ("ivy_to_cpp", "ivyc"),
    "show": ("ivy_show", "main"),
}


@dataclass(frozen=True)
class ProcessRun:
    """What one command line did, as the interpreter reports it.

    Attributes:
        ok: The process exited 0 and was not killed.
        output_lines: Its output, one string per line.
        message: One sentence on how it ended.
        duration: Wall-clock seconds.
        timed_out: It was killed at its timeout.
    """

    ok: bool
    output_lines: list[str]
    message: str
    duration: float
    timed_out: bool


class Interpreter(Protocol):
    """The interpreter every Ivy run starts in: the seam of this module."""

    executable: str

    def importable(self, module: str) -> bool:
        """Return whether ``ivy.<module>`` is importable by this interpreter."""
        ...

    async def run(
        self,
        argv: Sequence[str],
        *,
        cwd: str,
        env: dict[str, str] | None,
        timeout: float,
        slot: bool,
        name: str,
    ) -> ProcessRun:
        """Run *argv* in *cwd* and report how it ended.

        Args:
            argv: The command line, starting with :attr:`executable`.
            cwd: The working directory; Ivy resolves includes from it.
            env: The whole environment, or None to inherit this process's.
            timeout: Wall-clock seconds before the process is killed.
            slot: Whether the run waits for one of the shared concurrency
                slots.
            name: The tool's name, for the process registry and the logs.
        """
        ...


class ServerInterpreter:
    """This server's own interpreter, the one its Ivy runs start in.

    Ivy is started as ``<this interpreter> -c "from ivy.<module> import ..."``,
    or, for the probe, by importing :mod:`ivy_lsp.core.public_action_probe` the
    same way: never through a console script on PATH and never with ``-m``, which
    would import the entry module twice and register Ivy's parameters twice.
    """

    def __init__(self) -> None:
        """Bind to the interpreter running this process."""
        self.executable = sys.executable

    def importable(self, module: str) -> bool:
        """Return whether ``ivy.<module>`` is importable here, read now.

        Args:
            module: The entry module's name inside the ``ivy`` package.

        Returns:
            :func:`ivy_lsp.core.environment.ivy_entry_importable` of *module*.
        """
        return ivy_entry_importable(module)

    async def run(
        self,
        argv: Sequence[str],
        *,
        cwd: str,
        env: dict[str, str] | None,
        timeout: float,
        slot: bool,
        name: str,
    ) -> ProcessRun:
        """Run *argv* through the engine's subprocess runner.

        The run ends by itself once this server dies
        (:func:`~ivy_lsp.infra.utils.async_subprocess.ending_with_server`). It takes
        no code from *cwd* (:mod:`ivy_lsp.infra.utils.child_python`): Ivy finds the
        files that a model includes there, and never a module of its own.

        The runner reports a kill at the timeout only in its message, so this
        is the one place that message is read.

        Args:
            argv: The command line, ``[interpreter, "-c", program, ...]``.
            cwd: The working directory.
            env: The whole environment, or None to inherit this process's.
            timeout: Wall-clock seconds before the process is killed.
            slot: Whether the run waits for a concurrency slot.
            name: The tool's name.

        Returns:
            How the process ended.
        """
        interpreter, flag, program, *arguments = argv
        program = with_the_library_of_z3s_package(program)
        result = await run_ivy_subprocess(
            ending_with_server([interpreter, flag, program, *arguments]),
            name=name,
            timeout=timeout,
            cwd=cwd,
            env=env,
            use_semaphore=slot,
        )
        return ProcessRun(
            ok=result.success,
            output_lines=list(result.output_lines),
            message=result.message,
            duration=result.duration,
            timed_out="Timed out" in result.message,
        )


class Readiness(TypedDict):
    """Whether Ivy can run here.

    Attributes:
        ready: For each run (``check``, ``compile``, ``show``), whether the
            interpreter can import its Ivy module. The probe has no key: its
            caller reads ``check``'s.
        interpreter: The interpreter's path.
        refusal: None when every run is ready; otherwise the one sentence a
            caller shows, naming each Ivy module that does not import.
    """

    ready: dict[str, bool]
    interpreter: str
    refusal: str | None


# One Ivy run's result. Declared in the functional form because callers read
# its keys by subscript only, which the dead-code scan cannot see, and the
# class form would make each key a variable it reports as unused.
RunResult = TypedDict(
    "RunResult",
    {
        # The process exited cleanly, no diagnostic is an error, and (for a
        # check) no check failed.
        "success": bool,
        # Each diagnostic Ivy printed, keeping the ``file`` it named: a bare
        # name, an absolute or staged path, or "".
        "diagnostics": list[dict[str, Any]],
        "diagnostic_count": int,
        # One line on what went wrong, or "".
        "error_summary": str,
        # The output, without the blank lines around it.
        "raw_output": str,
        # Wall-clock seconds, to 0.01.
        "duration_seconds": float,
        # The run was killed at its timeout.
        "timed_out": bool,
        # How the process ended, as the interpreter words it; "" when nothing
        # started.
        "exit_message": str,
        # The run was not ready and started nothing.
        "cannot_run": bool,
        # A check's PASS and FAIL counts; None for other runs.
        "check_results": dict[str, Any] | None,
        # A compile's target; None for other runs.
        "target": str | None,
        # Why a compile's folder could not be prepared, so nothing started;
        # None for every other run.
        "staging_failed": str | None,
    },
)


#: A file name that a shell takes as one word, and no program takes as an option.
_PLAIN_NAME = re.compile(r"[\w.][\w.,+@%-]*")


@dataclass(frozen=True)
class RunWorkspace:
    """Where runs stage their files, read when each run starts.

    Attributes:
        resolver: The workspace's ``IncludeResolver``, or None.
        staging_dir: Its flat staging root, or None.
    """

    resolver: Any | None
    staging_dir: str | None


def _readiness_of(interpreter: Interpreter) -> Readiness:
    ready = {
        run: interpreter.importable(module) for run, (module, _) in _ENTRIES.items()
    }
    missing = [run for run, ok in ready.items() if not ok]
    return {
        "ready": ready,
        "interpreter": interpreter.executable,
        "refusal": _refusal_of(interpreter, missing) if missing else None,
    }


def _refusal_of(interpreter: Interpreter, runs: Sequence[str]) -> str:
    """The sentence naming the Ivy modules *runs* need and cannot import."""
    missing = [f"ivy.{_ENTRIES[run][0]}" for run in runs]
    verb = "is" if len(missing) == 1 else "are"
    return (
        f"Ivy cannot run here: {', '.join(missing)} {verb} not importable by "
        f"this server's interpreter ({interpreter.executable}), and every Ivy "
        "run starts in that interpreter, so Ivy must be installed into it."
    )


def _name_fault(path: str) -> str | None:
    """Why a file's name does not go into the line that Ivy gives to a shell."""
    name = os.path.basename(path)
    if _PLAIN_NAME.fullmatch(name):
        return None
    return (
        f"Ivy starts the C++ compiler through a shell, and the file name {name!r} has "
        "a character other than letters, digits and _ - . , + @ %, or begins with one "
        "of - , + @ %: rename the file"
    )


def readiness() -> Readiness:
    """Return whether this server can start a check, a compile and a show, read now.

    Returns:
        The readiness of :class:`ServerInterpreter`. Nothing is cached: an Ivy
        installed or removed while the server runs changes the next answer.
    """
    return _readiness_of(ServerInterpreter())


def document_diagnostics(result: RunResult, document: str) -> list[dict[str, Any]]:
    """Return the diagnostics of *result* that belong to *document*.

    A run of a test includes other files, and Ivy names the file of each
    diagnostic: a bare name, an absolute path, or the staged copy's path. A
    diagnostic belongs to the document when that file's basename is the
    document's. A diagnostic that names no file belongs to every document.

    Args:
        result: An Ivy run's result.
        document: The document's path.

    Returns:
        The diagnostics to show on *document*, in the run's order.
    """
    name = os.path.basename(document)
    return [
        diagnostic
        for diagnostic in result["diagnostics"]
        if not diagnostic.get("file") or os.path.basename(diagnostic["file"]) == name
    ]


def _as_text(lines: Sequence[str]) -> str:
    """*lines* as one text, without the blank lines around it.

    The first line keeps its indentation: a traceback is read by it.
    """
    return "\n".join(dropwhile(lambda line: not line.strip(), lines)).rstrip()


def _probe_result(run: ProcessRun) -> dict[str, Any]:
    """Read one probe's process into :meth:`IvyRunner.probe`'s closed shape."""
    marker = public_action_probe.RESULT_MARKER
    output = [line for line in run.output_lines if not line.startswith(marker)]
    # The tail opens at the first traceback when that is further back, so a reader
    # can always tell a crash from a probe that only printed no result, and finds
    # an exception of Ivy's that a later one of the chain came out of. One behind a
    # prefix, or an exception group's, opens it too.
    opened = [i for i, line in enumerate(output) if "Traceback (" in line]
    tail_start = max(0, min([len(output) - _PROBE_TAIL_LINES, *opened[:1]]))
    result_lines = [line for line in run.output_lines if line.startswith(marker)]

    status: str = "unparseable"
    isolates: dict[str, dict[str, Any]] = {}
    message: str | None
    if run.timed_out:
        status = "timeout"
        message = f"the public-action probe did not finish: {run.message}"
    elif not result_lines:
        message = f"the public-action probe printed no result line ({run.message})"
    else:
        try:
            status, isolates, message = _decode_probe_result(result_lines[-1])
        except ValueError as exc:
            message = f"the public-action probe's result line is malformed: {exc}"

    return {
        "status": status,
        "isolates": isolates,
        "message": message,
        # The result line stays out: its JSON can quote Ivy's error, which the
        # unanchored diagnostic patterns would read with the marker as a file.
        "diagnostics": parse_ivy_output("\n".join(output)),
        "duration_seconds": round(run.duration, 2),
        "raw_output_tail": _as_text(output[tail_start:]),
    }


def _decode_probe_result(
    line: str,
) -> tuple[str, dict[str, dict[str, Any]], str | None]:
    """Decode the probe's result line into ``(status, isolates, message)``.

    Args:
        line: The last output line carrying the probe's result marker.

    Returns:
        ``("ok", isolates, None)`` or ``("load_failed", {}, message)``.

    Raises:
        ValueError: The line is not the probe's shape; the message names what
            is wrong (``json.JSONDecodeError`` is a ``ValueError``).
    """
    payload = json.loads(line[len(public_action_probe.RESULT_MARKER) :])
    if not isinstance(payload, dict):
        raise ValueError("not a JSON object")
    status = payload.get("status")
    if status == "load_failed":
        child_message = payload.get("message")
        if not isinstance(child_message, str):
            raise ValueError("load_failed carries no message")
        return (
            status,
            {},
            f"the public-action probe stopped on Ivy's error: {child_message}",
        )
    if status != "ok":
        raise ValueError(f"unknown status {status!r}")

    raw_isolates = payload.get("isolates")
    if not isinstance(raw_isolates, dict):
        raise ValueError("ok carries no isolates object")
    isolates: dict[str, dict[str, Any]] = {}
    for name, entry in raw_isolates.items():
        if not isinstance(entry, dict) or set(entry) != _PROBE_ENTRY_KEYS:
            raise ValueError(
                f"isolate {name!r} is not "
                "{actions, skipped, skip_detail, error, crashed}"
            )
        actions, skipped = entry["actions"], entry["skipped"]
        skip_detail, error = entry["skip_detail"], entry["error"]
        crashed = entry["crashed"]
        if not isinstance(actions, list) or not all(
            isinstance(action, str) for action in actions
        ):
            raise ValueError(f"isolate {name!r}: actions is not a list of names")
        if skipped is not None and not (
            isinstance(skipped, str) and skipped in public_action_probe.SKIP_REASONS
        ):
            raise ValueError(f"isolate {name!r}: unknown skip reason {skipped!r}")
        if (skipped is None) != (skip_detail is None) or not isinstance(
            skip_detail, (str, type(None))
        ):
            raise ValueError(f"isolate {name!r}: skip_detail does not match skipped")
        if not isinstance(error, (str, type(None))):
            raise ValueError(f"isolate {name!r}: error is not a message")
        if not isinstance(crashed, (str, type(None))):
            raise ValueError(f"isolate {name!r}: crashed is not a message")
        if crashed is not None and (
            actions or skipped is not None or error is not None
        ):
            raise ValueError(f"isolate {name!r}: a crashed isolate is something else")
        if (skipped is not None or error is not None) and actions:
            raise ValueError(
                f"isolate {name!r}: a skipped or failed isolate lists actions"
            )
        if skipped is not None and error is not None:
            raise ValueError(f"isolate {name!r}: both skipped and failed")
        isolates[name] = dict(entry)
    return status, isolates, None


class IvyRunner:
    """Runs Ivy's checker, compiler, model display and public-action probe.

    Each call is one run on one file. One runner serves one host. It reads the
    workspace when each run starts, so a resolver built after the runner is the
    one a run stages through.
    """

    def __init__(
        self, interpreter: Interpreter, workspace: Callable[[], RunWorkspace]
    ) -> None:
        """Bind the runner to its interpreter and its workspace.

        Args:
            interpreter: The interpreter every run starts in.
            workspace: Returns where runs stage their files, when called.
        """
        self._interpreter = interpreter
        self._read_workspace = workspace

    def readiness(self) -> Readiness:
        """Return whether a check, a compile and a show can start here, read now."""
        return _readiness_of(self._interpreter)

    def refusal(self, run: str) -> str | None:
        """Return the sentence *run* would be refused with, asked now.

        Unlike the sentence of :meth:`readiness`, it names only the module
        *run* needs, whatever else does not import.

        Args:
            run: ``"check"``, ``"compile"`` or ``"show"``.

        Returns:
            None when *run* can start; otherwise the ``error_summary`` its
            result would carry.
        """
        if self._interpreter.importable(_ENTRIES[run][0]):
            return None
        return _refusal_of(self._interpreter, [run])

    async def check(
        self,
        path: str,
        *,
        isolate: str | None = None,
        action: str | None = None,
        seed: int | None = None,
        coi: bool = True,
        timeout: float = 120.0,
    ) -> RunResult:
        """Run Ivy's checker on *path*.

        The arguments are forwarded, not validated: the caller owns validation.
        The command line ends ``coi=false`` (only when *coi* is False),
        ``isolate=``, ``action=``, ``seed=`` (each only when given), then the
        staged copy's basename.

        Args:
            path: The ``.ivy`` file to check.
            isolate: Ivy's ``isolate=``; None checks every isolate.
            action: Ivy's ``action=``: check only that exported action's
                preservation of the invariants. None adds nothing.
            seed: Ivy's ``seed=``, the solver's random seed. 0 and None add
                nothing: Ivy's default seed is 0, so they are the same run.
            coi: False turns off Ivy's cone-of-influence reduction.
            timeout: Wall-clock seconds before the run is killed.

        Returns:
            The run's result. A timed-out run's ``error_summary`` starts with
            how it ended and keeps what the partial output revealed.
        """
        tool = "ivy_check"
        refusal = self.refusal("check")
        if refusal is not None:
            return self._cannot_run(tool, path, refusal)
        args = []
        if not coi:
            args.append("coi=false")
        if isolate:
            args.append(f"isolate={isolate}")
        if action:
            args.append(f"action={action}")
        if seed:
            args.append(f"seed={seed}")
        with timed_phase(
            log,
            category=LogCategory.PERFORMANCE,
            phase="verification",
            name=tool,
            channel="tool",
            payload={
                "filepath": path,
                "isolate": isolate,
                "action": action,
                "seed": seed,
            },
        ):
            run = await self._launch(
                "check", path, args, self._read_workspace(), timeout=timeout, slot=True
            )
            text = "\n".join(run.output_lines)
            diagnostics = parse_ivy_output(text)
            check_results = parse_check_results(text)

        summary = extract_error_summary(text, diagnostics, check_results)
        if run.timed_out:
            # The bare timeout message says nothing about how far the run got
            # or which isolate stalled; the partial output may.
            summary = f"{run.message}. {summary}" if summary else run.message
        result = self._shape(
            run,
            _as_text(run.output_lines),
            diagnostics,
            summary,
            success=check_results["failed"] == 0,
            check_results=check_results,
        )
        self._log_completed(
            tool,
            result,
            {"filepath": path, "isolate": isolate, "action": action, "seed": seed},
        )
        return result

    async def compile(
        self,
        path: str,
        *,
        target: str = "test",
        isolate: str | None = None,
        timeout: float = 300.0,
    ) -> RunResult:
        """Run Ivy's compiler on *path*, in a compile folder.

        The compile runs in its own compile folder
        (:mod:`ivy_lsp.core.compile_folder`), which mirrors the folder *path*
        is opened through and is removed when the compile ends, output
        included. When the folder cannot be prepared -- the workspace marker
        puts *path* in a layer the server has no folder linking it for -- the
        compiler never runs and the result is a failed run whose
        ``staging_failed`` and ``error_summary`` give the cause; it never
        raises. So it is for a file whose name, or that of the file a link in its
        place leads to, has a character that may mean something to a shell: Ivy
        starts the C++ compiler through one.

        Args:
            path: The ``.ivy`` file to compile.
            target: Ivy's ``target=``.
            isolate: Ivy's ``isolate=``; None adds nothing.
            timeout: Wall-clock seconds before the run is killed.

        Returns:
            The run's result.
        """
        tool = "ivyc"
        refusal = self.refusal("compile")
        if refusal is not None:
            return self._cannot_run(tool, path, refusal, target=target)
        args = [f"target={target}"]
        if isolate:
            args.append(f"isolate={isolate}")
        with timed_phase(
            log,
            category=LogCategory.PERFORMANCE,
            phase="verification",
            name=tool,
            channel="tool",
            payload={"filepath": path, "target": target, "isolate": isolate},
        ):
            where = self._read_workspace()
            env = None
            z3_dir = detect_z3_dir()
            if z3_dir:
                env = {**os.environ, "Z3DIR": z3_dir}
            picked, label = staging_target_for(path, where.staging_dir, where.resolver)
            failure = _name_fault(path) or _name_fault(picked)
            if failure is None:
                folder = prepare_compile_folder(
                    path, picked, label, where.staging_dir, where.resolver
                )
                failure = folder.failure
            if failure is not None:
                failed = self._staging_failed(failure, target)
                self._log_completed(
                    tool,
                    failed,
                    {"filepath": path, "target": target, "isolate": isolate},
                )
                return failed
            try:
                run = await self._start(
                    "compile",
                    folder.entry,
                    args,
                    folder.path,
                    timeout=timeout,
                    slot=True,
                    env=env,
                )
            finally:
                folder.remove()
            text = _as_text(run.output_lines)
            diagnostics = parse_ivy_output(text)

        result = self._shape(
            run,
            text,
            diagnostics,
            extract_error_summary(text, diagnostics),
            target=target,
        )
        self._log_completed(
            tool, result, {"filepath": path, "target": target, "isolate": isolate}
        )
        return result

    async def show(
        self,
        path: str,
        *,
        isolate: str | None = None,
        coi: bool = True,
        timeout: float = 30.0,
    ) -> RunResult:
        """Run Ivy's model display on *path*.

        It runs without waiting for a concurrency slot: it is short, and the
        editor waits on it.

        Args:
            path: The ``.ivy`` file to show.
            isolate: Ivy's ``isolate=``; None adds nothing.
            coi: False turns off Ivy's cone-of-influence reduction.
            timeout: Wall-clock seconds before the run is killed.

        Returns:
            The run's result.
        """
        tool = "ivy_show"
        refusal = self.refusal("show")
        if refusal is not None:
            return self._cannot_run(tool, path, refusal)
        args = []
        if not coi:
            args.append("coi=false")
        if isolate:
            args.append(f"isolate={isolate}")
        with timed_phase(
            log,
            category=LogCategory.PERFORMANCE,
            phase="verification",
            name=tool,
            channel="tool",
            payload={"filepath": path, "isolate": isolate, "coi": coi},
        ):
            run = await self._launch(
                "show", path, args, self._read_workspace(), timeout=timeout, slot=False
            )
            text = _as_text(run.output_lines)
            diagnostics = parse_ivy_output(text)

        result = self._shape(
            run, text, diagnostics, extract_error_summary(text, diagnostics)
        )
        self._log_completed(tool, result, {"filepath": path, "isolate": isolate})
        return result

    async def probe(self, path: str, *, timeout: float = 120.0) -> dict[str, Any]:
        """Return every isolate's public actions, as Ivy's checker would check them.

        The public-action probe. One process loads the file once and walks the
        checker's own per-isolate loop with no solver call; the child's code
        and its result line are :mod:`ivy_lsp.core.public_action_probe`'s. The
        file is opened as :meth:`check` opens it, through its staged copy.
        Nothing is cached here. The caller reads readiness first: a probe
        started where Ivy is not importable is ``unparseable``.

        Args:
            path: The ``.ivy`` file to probe.
            timeout: Wall-clock seconds before the probe is killed.

        Returns:
            A dict with exactly these keys, whatever the status:

            - ``status``, one of:

              - ``"ok"``: the file loaded, and ``isolates`` holds every
                isolate, including any whose ``create_isolate`` failed (see
                ``error``).
              - ``"timeout"``: the probe was killed at *timeout*. This wins
                even over a result line printed before the kill.
              - ``"load_failed"``: the module itself did not load. (Read as
                FAIL ``diagnostic_error``, as a check reads a model that fails
                to load.)
              - ``"unparseable"``: the probe ended with no result line, or with
                one that is not its shape: a crash, Ivy's usage exit, a missing
                file, or a child from another revision. Never an empty success.
            - ``isolates``: on ``ok``, ``{name: entry}``; otherwise ``{}``.
              Every entry has exactly the keys ``actions``, ``skipped``,
              ``skip_detail``, ``error`` and ``crashed``, and is one of four kinds:

              - checkable: ``actions`` lists the isolate's public actions as
                sorted bare names (``ext:`` stripped); the other four are
                None.
              - skipped, because the checker never checks an action there:
                ``actions`` is ``[]``, ``skipped`` is a key of
                :data:`~ivy_lsp.core.public_action_probe.SKIP_REASONS`
                (``extract``, ``trusted``, ``isolate_proof``, or ``method`` for
                a non-``ic`` method such as ``mc``), and ``skip_detail`` is the
                phrase to quote, naming the method for ``method``.
              - failed: ``actions`` is ``[]`` and ``error`` is Ivy's own error,
                which ``create_isolate`` raised, or printed before it exited,
                for this isolate alone. It is not in ``diagnostics``;
                :func:`parse_ivy_output` reads it.
              - crashed: ``actions`` is ``[]`` and ``crashed`` is the exception
                of Python's that ``create_isolate`` died on for this isolate
                alone, or says how Ivy exited there with no error printed. It
                says nothing of the model.

              Under ``#lang ivy1.7`` the isolate ``this`` is always present and
              never skipped.
            - ``message``: None on ``ok``. Otherwise one sentence saying what
              happened; on ``load_failed`` it carries Ivy's error.
            - ``diagnostics``: :func:`parse_ivy_output` of the output with the
              result line excluded (Ivy's warnings on ``ok``, its error on
              ``load_failed``).
            - ``duration_seconds``: wall-clock seconds, to 0.01.
            - ``raw_output_tail``: the output's last lines, result line
              excluded, from the first traceback on where that is more.
        """
        with timed_phase(
            log,
            category=LogCategory.PERFORMANCE,
            phase="verification",
            name="public_action_probe",
            channel="tool",
            payload={"filepath": path},
        ):
            where = self._read_workspace()
            staged = resolve_staging_path(
                path, where.staging_dir, resolver=where.resolver
            )
            argv = [
                self._interpreter.executable,
                "-c",
                f"import sys; from {public_action_probe.__name__} import main; "
                "sys.exit(main())",
                os.path.basename(staged),
            ]
            run = await self._interpreter.run(
                argv,
                cwd=os.path.dirname(staged),
                env=None,
                timeout=timeout,
                slot=True,
                name="public_action_probe",
            )

        result = _probe_result(run)
        log_phase(
            log,
            category=LogCategory.DIAGNOSTIC,
            phase="verification",
            message="public-action probe completed",
            data={
                "filepath": path,
                "status": result["status"],
                "isolate_count": len(result["isolates"]),
            },
            level=logging.INFO,
        )
        return result

    async def _launch(
        self,
        run: str,
        path: str,
        args: list[str],
        where: RunWorkspace,
        *,
        timeout: float,
        slot: bool,
        env: dict[str, str] | None = None,
    ) -> ProcessRun:
        staged = resolve_staging_path(path, where.staging_dir, resolver=where.resolver)
        return await self._start(
            run,
            os.path.basename(staged),
            args,
            os.path.dirname(staged),
            timeout=timeout,
            slot=slot,
            env=env,
        )

    async def _start(
        self,
        run: str,
        entry: str,
        args: list[str],
        cwd: str,
        *,
        timeout: float,
        slot: bool,
        env: dict[str, str] | None = None,
    ) -> ProcessRun:
        module, function = _ENTRIES[run]
        argv = [
            self._interpreter.executable,
            "-c",
            f"import sys; from ivy.{module} import {function}; sys.exit({function}())",
            *args,
            entry,
        ]
        return await self._interpreter.run(
            argv,
            cwd=cwd,
            env=env,
            timeout=timeout,
            slot=slot,
            name="ivyc" if run == "compile" else module,
        )

    @staticmethod
    def _staging_failed(cause: str, target: str) -> RunResult:
        """A compile whose compile folder could not be prepared: nothing ran."""
        return {
            "success": False,
            "diagnostics": [],
            "diagnostic_count": 0,
            "error_summary": f"staging failed: {cause}",
            "raw_output": "",
            "duration_seconds": 0.0,
            "timed_out": False,
            "exit_message": "",
            "cannot_run": False,
            "check_results": None,
            "target": target,
            "staging_failed": cause,
        }

    @staticmethod
    def _cannot_run(
        tool: str, path: str, refusal: str, target: str | None = None
    ) -> RunResult:
        log_phase(
            log,
            category=LogCategory.DIAGNOSTIC,
            phase="verification",
            message=f"{tool} cannot run",
            data={"filepath": path, "refusal": refusal},
            level=logging.INFO,
        )
        return {
            "success": False,
            "diagnostics": [],
            "diagnostic_count": 0,
            "error_summary": refusal,
            "raw_output": "",
            "duration_seconds": 0.0,
            "timed_out": False,
            "exit_message": "",
            "cannot_run": True,
            "check_results": None,
            "target": target,
            "staging_failed": None,
        }

    @staticmethod
    def _shape(
        run: ProcessRun,
        raw_output: str,
        diagnostics: list[dict[str, Any]],
        error_summary: str,
        *,
        success: bool = True,
        check_results: dict[str, Any] | None = None,
        target: str | None = None,
    ) -> RunResult:
        return {
            "success": run.ok
            and success
            and not any(d["severity"] == "error" for d in diagnostics),
            "diagnostics": diagnostics,
            "diagnostic_count": len(diagnostics),
            "error_summary": error_summary,
            "raw_output": raw_output,
            "duration_seconds": round(run.duration, 2),
            "timed_out": run.timed_out,
            "exit_message": run.message,
            "cannot_run": False,
            "check_results": check_results,
            "target": target,
            "staging_failed": None,
        }

    @staticmethod
    def _log_completed(tool: str, result: RunResult, data: dict[str, Any]) -> None:
        log_phase(
            log,
            category=LogCategory.DIAGNOSTIC,
            phase="verification",
            message=f"{tool} completed",
            data={
                **data,
                "success": result["success"],
                "diagnostic_count": result["diagnostic_count"],
            },
            level=logging.INFO,
        )
