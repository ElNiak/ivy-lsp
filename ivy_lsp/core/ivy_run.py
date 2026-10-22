"""Ivy runs and readiness: one run of one Ivy tool on one file.

An **Ivy run** opens the file through its staged copy and starts Ivy under the
server's own interpreter. Its output is parsed once, and each diagnostic keeps
the file Ivy named for it. **Readiness** is whether that interpreter can import
the Ivy module a run would start; a run that is not ready starts nothing and
says why. ``CONTEXT.md`` holds both terms.

The interpreter is the one seam: :class:`Interpreter` answers whether a module
is importable and runs a command line. :class:`ServerInterpreter` is this
server's; tests pass a scripted one. Staging, the Z3 directory and Ivy's
standard library stay with :mod:`ivy_lsp.core.verification` and
:mod:`ivy_lsp.core.environment`, which own them.
"""

from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass
from typing import Any, Callable, Protocol, Sequence, TypedDict

from ivy_lsp.core.environment import detect_z3_dir, ivy_entry_importable, ivy_stdlib_dir
from ivy_lsp.core.verification import (
    _containment_warning,
    _find_staging_root,
    _stage_workspace_files,
    resolve_staging_path,
)
from ivy_lsp.core.workspace.detection import _IVYWORKSPACE_FILENAME
from ivy_lsp.infra.observability import LogCategory, log_phase, timed_phase
from ivy_lsp.infra.utils.async_subprocess import run_ivy_subprocess
from ivy_lsp.infra.utils.ivy_output import (
    extract_error_summary,
    parse_check_results,
    parse_ivy_output,
)

log = logging.getLogger(__name__)

# Each run's Ivy entry point: the module the interpreter must import, and the
# function its prelude calls.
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
    never through a console script on PATH and never with ``-m``, which would
    import the entry module twice and register Ivy's parameters twice.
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

        The runner reports a kill at the timeout only in its message, so this
        is the one place that message is read.

        Args:
            argv: The command line.
            cwd: The working directory.
            env: The whole environment, or None to inherit this process's.
            timeout: Wall-clock seconds before the process is killed.
            slot: Whether the run waits for a concurrency slot.
            name: The tool's name.

        Returns:
            How the process ended.
        """
        result = await run_ivy_subprocess(
            argv, name=name, timeout=timeout, cwd=cwd, env=env, use_semaphore=slot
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
            interpreter can import its Ivy module.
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
        # The output, stripped.
        "raw_output": str,
        # Wall-clock seconds, to 0.01.
        "duration_seconds": float,
        # The run was killed at its timeout.
        "timed_out": bool,
        # The run was not ready and started nothing.
        "cannot_run": bool,
        # A check's PASS and FAIL counts; None for other runs.
        "check_results": dict[str, Any] | None,
        # A compile's target; None for other runs.
        "target": str | None,
        # What went wrong staging a compile's workspace.
        "staging_warnings": list[str],
    },
)


@dataclass(frozen=True)
class RunWorkspace:
    """Where runs stage their files, read when each run starts.

    Attributes:
        resolver: The workspace's ``IncludeResolver``, or None.
        staging_dir: Its flat staging root, or None.
        workspace_root: The workspace root, or ``""``.
    """

    resolver: Any | None
    staging_dir: str | None
    workspace_root: str


def _readiness_of(interpreter: Interpreter) -> Readiness:
    ready = {
        run: interpreter.importable(module) for run, (module, _) in _ENTRIES.items()
    }
    missing = [f"ivy.{_ENTRIES[run][0]}" for run, ok in ready.items() if not ok]
    refusal = None
    if missing:
        verb = "is" if len(missing) == 1 else "are"
        refusal = (
            f"Ivy cannot run here: {', '.join(missing)} {verb} not importable by "
            f"this server's interpreter ({interpreter.executable}), and every Ivy "
            "run starts in that interpreter, so Ivy must be installed into it."
        )
    return {
        "ready": ready,
        "interpreter": interpreter.executable,
        "refusal": refusal,
    }


def readiness() -> Readiness:
    """Return whether this server's interpreter can start each Ivy run, read now.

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


class IvyRunner:
    """Runs Ivy's checker, compiler and model display on one file at a time.

    One runner serves one host. It reads the workspace when each run starts, so
    a resolver built after the runner is the one a run stages through.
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
        """Return whether this runner's interpreter can start each run, read now."""
        return _readiness_of(self._interpreter)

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
        if not self._can_start("check"):
            return self._cannot_run(tool, path)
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
            text.strip(),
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
        """Run Ivy's compiler on *path*.

        For ``target=test``, the ``.ivy`` files of the workspace layer holding
        *path* are copied into Ivy's standard-library directory for the run's
        duration and removed after it. Each way staging goes quietly wrong is
        on the result's ``staging_warnings`` and in its ``error_summary``:
        staging nothing makes the compile fail later with missing includes
        that read like a model defect.

        Args:
            path: The ``.ivy`` file to compile.
            target: Ivy's ``target=``.
            isolate: Ivy's ``isolate=``; None adds nothing.
            timeout: Wall-clock seconds before the run is killed.

        Returns:
            The run's result.
        """
        tool = "ivyc"
        if not self._can_start("compile"):
            return self._cannot_run(tool, path, target=target)
        args = [f"target={target}"]
        if isolate:
            args.append(f"isolate={isolate}")
        staged_files: list[str] = []
        staging_warnings: list[str] = []
        with timed_phase(
            log,
            category=LogCategory.PERFORMANCE,
            phase="verification",
            name=tool,
            channel="tool",
            payload={"filepath": path, "target": target, "isolate": isolate},
        ):
            where = self._read_workspace()
            if target == "test":
                staged_files = self._stage_layer(path, where, staging_warnings)
            env = None
            z3_dir = detect_z3_dir()
            if z3_dir:
                env = {**os.environ, "Z3DIR": z3_dir}
            try:
                run = await self._launch(
                    "compile",
                    path,
                    args,
                    where,
                    timeout=timeout,
                    slot=True,
                    env=env,
                    build=True,
                )
            finally:
                for staged in staged_files:
                    try:
                        os.remove(staged)
                    except OSError as exc:
                        log.warning(
                            "Could not remove the staged file %s: %s", staged, exc
                        )
            text = "\n".join(run.output_lines).strip()
            diagnostics = parse_ivy_output(text)

        summary = extract_error_summary(text, diagnostics)
        if staging_warnings:
            # A staging problem is usually why a compile failed, and
            # error_summary is the field a failed compile is read through.
            joined = "; ".join(staging_warnings)
            summary = (
                f"{summary} (staging: {joined})" if summary else f"staging: {joined}"
            )
        result = self._shape(
            run,
            text,
            diagnostics,
            summary,
            target=target,
            staging_warnings=staging_warnings,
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
        if not self._can_start("show"):
            return self._cannot_run(tool, path)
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
            text = "\n".join(run.output_lines).strip()
            diagnostics = parse_ivy_output(text)

        result = self._shape(
            run, text, diagnostics, extract_error_summary(text, diagnostics)
        )
        self._log_completed(tool, result, {"filepath": path, "isolate": isolate})
        return result

    def _can_start(self, run: str) -> bool:
        return self._interpreter.importable(_ENTRIES[run][0])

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
        build: bool = False,
    ) -> ProcessRun:
        staged = resolve_staging_path(path, where.staging_dir, resolver=where.resolver)
        cwd = os.path.dirname(staged)
        if build:
            os.makedirs(os.path.join(cwd, "build"), exist_ok=True)
        module, function = _ENTRIES[run]
        argv = [
            self._interpreter.executable,
            "-c",
            f"import sys; from ivy.{module} import {function}; sys.exit({function}())",
            *args,
            os.path.basename(staged),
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
    def _stage_layer(path: str, where: RunWorkspace, warnings: list[str]) -> list[str]:
        root = _find_staging_root(path, warnings=warnings)
        include_dir = ivy_stdlib_dir()
        if root is None:
            warnings.append(
                f"no {_IVYWORKSPACE_FILENAME} found above {path}; "
                "no workspace files were staged"
            )
            return []
        if not (include_dir and os.path.isdir(include_dir)):
            warnings.append(
                "Ivy's include directory could not be located; "
                "no workspace files were staged"
            )
            return []
        divergence = _containment_warning(root, where.workspace_root)
        if divergence is not None:
            warnings.append(divergence)
        staged = _stage_workspace_files(root, include_dir)
        if not staged:
            warnings.append(f"staged 0 .ivy files from {root}")
        return staged

    def _cannot_run(self, tool: str, path: str, target: str | None = None) -> RunResult:
        refusal = self.readiness()["refusal"] or ""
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
            "cannot_run": True,
            "check_results": None,
            "target": target,
            "staging_warnings": [],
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
        staging_warnings: list[str] | None = None,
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
            "cannot_run": False,
            "check_results": check_results,
            "target": target,
            "staging_warnings": staging_warnings or [],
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
