"""Shared verification functions for both LSP and MCP code paths.

These functions encapsulate staging-dir resolution, auto-isolate detection,
and subprocess execution. They are called by:
- lsp/commands.py (the editor's ivy/verify, ivy/compile and ivy/showModel)
- lsp/diagnostics/compute.py (the deep check run on every save)
- mcp/tools/verification.py (the MCP tools ivy_verify, ivy_compile and
  ivy_model_info)
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import sys
from typing import Any

from ivy_lsp.core import public_action_probe
from ivy_lsp.core.environment import detect_z3_dir, ivy_stdlib_dir
from ivy_lsp.core.library_staging import LibraryStaging, stage_library
from ivy_lsp.infra.observability import LogCategory, log_phase, timed_phase
from ivy_lsp.infra.utils.async_subprocess import SubprocessResult, run_ivy_subprocess
from ivy_lsp.infra.utils.ivy_output import (
    extract_error_summary,
    parse_check_results,
    parse_ivy_output,
)

log = logging.getLogger(__name__)


def staging_target_for(
    filepath: str,
    staging_dir: str | None = None,
    resolver: Any | None = None,
) -> tuple[str, str]:
    """Return the path a compiler should open *filepath* through, and its label.

    The one staging policy for every compiler -- ``ivy_check``, ``ivyc`` and
    the Tier-3 compile worker -- each of which runs with
    ``cwd = os.path.dirname(path)``, because Ivy's include search is the CWD,
    then the stdlib directory, nothing else.

    - **Layered workspace** (the resolver's ``_file_to_layer`` is non-empty,
      ``IncludeResolver.resolve()``'s own predicate): a file mapped to a layer
      whose staging directory holds its basename opens through that copy
      (``layer:<id>``). Any other file -- in no layer, or with no staged
      copy -- opens through its realpath, from the real file's directory
      (``source_dir``): the same-dir + stdlib chain the parser resolves for
      it, whose same-dir step reads the realpath's directory. Never the
      flat root: it holds one copy per basename across every layer, so a
      test compiled there can include another layer's same-named file.
    - **Unlayered workspace, or no resolver**: the flat root when it stages
      the basename (``flat``), else *filepath* as given (``source_dir``).

    The layer lookup keys by ``os.path.realpath``, as the resolver's maps
    do. When the resolver has a ``_staging_lock``, the maps are read under
    it -- the same lock ``resolve()`` takes to snapshot them, and nothing
    more: the resolver's own writers assign the maps without it.

    Args:
        filepath: The source file to compile.
        staging_dir: The flat staging root, or None.
        resolver: The workspace's ``IncludeResolver``, or None.

    Returns:
        ``(path, label)``: the path to hand the compiler, and one of
        ``layer:<id>``, ``flat`` or ``source_dir``.
    """
    basename = os.path.basename(filepath)

    if resolver is not None:
        real = os.path.realpath(filepath)
        lock = getattr(resolver, "_staging_lock", None)
        layer_id = layer_dir = None
        with lock if lock is not None else contextlib.nullcontext():
            file_to_layer = getattr(resolver, "_file_to_layer", None) or {}
            layered = bool(file_to_layer)
            if layered:
                layer_id = file_to_layer.get(real)
            if layer_id is not None:
                partition_staging = getattr(resolver, "_partition_staging", None) or {}
                layer_dir = partition_staging.get(layer_id)
        if layer_dir:
            candidate = os.path.join(layer_dir, basename)
            if os.path.exists(candidate):
                return candidate, f"layer:{layer_id}"
        if layered:
            # The real file's directory, as the parser's same-dir step reads
            # it -- not a file-level symlink's.
            return real, "source_dir"

    if staging_dir is not None:
        staged = os.path.join(staging_dir, basename)
        if os.path.exists(staged):
            return staged, "flat"

    return filepath, "source_dir"


def resolve_staging_path(
    filepath: str,
    staging_dir: str | None = None,
    resolver: Any | None = None,
) -> str:
    """Resolve *filepath* to the path a compiler should open it through.

    Ivy's include resolution is CWD-relative, so callers run the compiler
    with ``cwd = os.path.dirname(<result>)``. The policy -- the file's own
    layer staging directory; in a layered workspace otherwise the file's own
    directory; the flat root only for an unlayered workspace or no resolver
    -- is :func:`staging_target_for`'s; this returns its path alone.

    Args:
        filepath: The source file to compile.
        staging_dir: The flat staging root, or None.
        resolver: The workspace's ``IncludeResolver``, or None.

    Returns:
        The staged copy to open; in a layered workspace, otherwise
        *filepath*'s realpath; else *filepath* itself.
    """
    return staging_target_for(filepath, staging_dir, resolver)[0]


async def run_ivy_check(
    filepath: str,
    isolate: str | None = None,
    staging_dir: str | None = None,
    timeout: float = 120.0,
    resolver: Any | None = None,
    action: str | None = None,
    seed: int | None = None,
    coi: bool = True,
) -> dict[str, Any]:
    """Run ivy_check and return structured diagnostics.

    If staging_dir is provided, resolves the filepath through it
    so that include resolution works correctly.

    The arguments are forwarded, not validated: the caller owns validation.
    The command is ``coi=false`` (only when *coi* is False), ``isolate=``,
    ``action=``, ``seed=`` (each only when given), then the basename.

    Args:
        filepath: The ``.ivy`` file to check.
        isolate: Ivy's ``isolate=``; None checks every isolate.
        staging_dir: The flat staging root, or None.
        timeout: Wall-clock seconds before the run is killed.
        resolver: The workspace's ``IncludeResolver``, or None.
        action: Ivy's ``action=`` (``ivy_check.py:43``): check only that
            exported action's preservation of the invariants. None adds
            nothing.
        seed: Ivy's ``seed=`` (Z3's ``smt.random_seed``, ``ivy_solver.py:46``).
            0 and None add nothing: Ivy's default seed is 0, so they are the
            same run (map #9's 33 ruling 1).
        coi: False adds ``coi=false``, which turns off Ivy's
            cone-of-influence reduction; True adds nothing.

    Returns:
        ``success``, ``diagnostics``, ``diagnostic_count``, ``error_summary``,
        ``check_results``, ``raw_output`` and ``duration_seconds``, plus
        ``timed_out: True`` when the run hit *timeout*.
    """
    with timed_phase(
        log,
        category=LogCategory.PERFORMANCE,
        phase="verification",
        name="ivy_check",
        channel="tool",
        payload={
            "filepath": filepath,
            "isolate": isolate,
            "action": action,
            "seed": seed,
        },
    ):
        resolved = resolve_staging_path(filepath, staging_dir, resolver=resolver)
        cwd = os.path.dirname(resolved)
        cmd = _ivy_entry_command("ivy_check", "main")
        if not coi:
            cmd.append("coi=false")
        if isolate:
            cmd.append(f"isolate={isolate}")
        if action:
            cmd.append(f"action={action}")
        if seed:
            cmd.append(f"seed={seed}")
        cmd.append(os.path.basename(resolved))

        result = await run_ivy_subprocess(
            cmd, name="ivy_check", timeout=timeout, cwd=cwd
        )
        raw_output = "\n".join(result.output_lines)
        diagnostics = parse_ivy_output(raw_output)
        check_results = parse_check_results(raw_output)

    timed_out = "Timed out" in result.message
    response: dict[str, Any] = {
        "success": result.success
        and not any(d["severity"] == "error" for d in diagnostics)
        and check_results["failed"] == 0,
        "diagnostics": diagnostics,
        "diagnostic_count": len(diagnostics),
        "error_summary": extract_error_summary(raw_output, diagnostics, check_results),
        "check_results": check_results,
        "raw_output": raw_output.strip(),
        "duration_seconds": round(result.duration, 2),
    }
    if timed_out:
        response["timed_out"] = True
        # Keep whatever the partial output revealed. The bare timeout message
        # alone says nothing about how far the run got or which isolate stalled,
        # and the runner now returns the bytes written before the kill.
        partial_summary = response["error_summary"]
        response["error_summary"] = (
            f"{result.message}. {partial_summary}"
            if partial_summary
            else result.message
        )
    log_phase(
        log,
        category=LogCategory.DIAGNOSTIC,
        phase="verification",
        message="ivy_check completed",
        data={
            "filepath": filepath,
            "isolate": isolate,
            "action": action,
            "seed": seed,
            "success": response["success"],
            "diagnostic_count": response["diagnostic_count"],
        },
        level=logging.INFO,
    )
    return response


# Lines of the probe's output (the result line excluded) kept on every shape.
_PROBE_TAIL_LINES = 40

# One isolate's entry in an `ok` result: exactly these keys.
_PROBE_ENTRY_KEYS = frozenset({"actions", "skipped", "skip_detail", "error"})


async def probe_public_actions(
    filepath: str,
    staging_dir: str | None = None,
    timeout: float = 120.0,
    resolver: Any | None = None,
) -> dict[str, Any]:
    """Return every isolate's public actions, as ``ivy_check`` would check them.

    The public-action probe (Engine Landing 67 R1). One subprocess loads the
    file once under the canonical Ivy and walks ``ivy_check``'s own
    per-isolate loop with no solver call; the child's code and its result
    line are :mod:`ivy_lsp.core.public_action_probe`'s. It is staged and run
    as :func:`run_ivy_check` is: the same :func:`resolve_staging_path`,
    ``cwd`` the staged copy's directory, the basename as the argument,
    ``sys.executable -c`` (never ``-m``), through :func:`run_ivy_subprocess`
    with *timeout*.

    Nothing is cached here. The cache, keyed by the closure fingerprint, is
    the MCP layer's (67 R1, R2).

    Args:
        filepath: The ``.ivy`` file to probe.
        staging_dir: The flat staging root, or None.
        timeout: Wall-clock seconds before the probe is killed. The caller
            takes it out of its own budget (67 R3).
        resolver: The workspace's ``IncludeResolver``, or None.

    Returns:
        A dict with exactly these keys, whatever the status:

        - ``status``, one of:

          - ``"ok"``: the file loaded, and ``isolates`` holds every isolate,
            including any whose ``create_isolate`` failed (see ``error``).
          - ``"timeout"``: the run hit *timeout*. This wins even over a result
            line printed before the kill, by the predicate
            :func:`run_ivy_check` uses for ``timed_out``. (67 R3: INCOMPLETE
            ``timeout``.)
          - ``"load_failed"``: the module itself did not load. (Read as FAIL
            ``diagnostic_error``, as a check reads a model that fails to
            load.)
          - ``"unparseable"``: the run ended with no result line, or with one
            that is not the probe's shape: a crash, Ivy's usage exit, a
            missing file, or a child from another revision. Never an empty
            success.
        - ``isolates``: on ``ok``, ``{name: entry}``; otherwise ``{}``. Every
          entry has exactly the keys ``actions``, ``skipped``, ``skip_detail``
          and ``error``, and is one of three kinds:

          - checkable: ``actions`` lists the isolate's public actions as
            sorted bare names (``ext:`` stripped); the other three are None.
          - skipped, because ``ivy_check`` never checks an action there:
            ``actions`` is ``[]``, ``skipped`` is a key of
            :data:`~ivy_lsp.core.public_action_probe.SKIP_REASONS`
            (``extract``, ``trusted``, ``isolate_proof``, or ``method`` for a
            non-``ic`` method such as ``mc``), and ``skip_detail`` is the
            phrase to quote, naming the method for ``method``.
          - failed: ``actions`` is ``[]`` and ``error`` is the ``IvyError``
            message ``create_isolate`` raised for this isolate alone (read as
            FAIL ``diagnostic_error`` when an action-scoped check names it as
            its isolate, and as nothing for any other isolate). It is not in
            ``diagnostics``; :func:`parse_ivy_output` reads it.

          Under ``#lang ivy1.7`` the isolate ``this`` is always present and
          never skipped.
        - ``message``: None on ``ok``. Otherwise one sentence saying what
          happened; on ``load_failed`` it carries Ivy's error.
        - ``diagnostics``: :func:`parse_ivy_output` of the output with the
          result line excluded (Ivy's warnings on ``ok``, its error on
          ``load_failed``).
        - ``duration_seconds``: the run's wall-clock seconds, to 0.01.
        - ``raw_output_tail``: the output's last lines, result line excluded.
    """
    with timed_phase(
        log,
        category=LogCategory.PERFORMANCE,
        phase="verification",
        name="public_action_probe",
        channel="tool",
        payload={"filepath": filepath},
    ):
        resolved = resolve_staging_path(filepath, staging_dir, resolver=resolver)
        cwd = os.path.dirname(resolved)
        cmd = [
            sys.executable,
            "-c",
            f"import sys; from {public_action_probe.__name__} import main; "
            "sys.exit(main())",
            os.path.basename(resolved),
        ]
        result = await run_ivy_subprocess(
            cmd, name="public_action_probe", timeout=timeout, cwd=cwd
        )

    response = _probe_response(result)
    log_phase(
        log,
        category=LogCategory.DIAGNOSTIC,
        phase="verification",
        message="public-action probe completed",
        data={
            "filepath": filepath,
            "status": response["status"],
            "isolate_count": len(response["isolates"]),
        },
        level=logging.INFO,
    )
    return response


def _probe_response(result: SubprocessResult) -> dict[str, Any]:
    """Read one probe run into :func:`probe_public_actions`'s closed shape."""
    marker = public_action_probe.RESULT_MARKER
    output = [line for line in result.output_lines if not line.startswith(marker)]
    result_lines = [line for line in result.output_lines if line.startswith(marker)]

    status: str = "unparseable"
    isolates: dict[str, dict[str, Any]] = {}
    message: str | None
    if "Timed out" in result.message:
        status = "timeout"
        message = f"the public-action probe did not finish: {result.message}"
    elif not result_lines:
        message = f"the public-action probe printed no result line ({result.message})"
    else:
        try:
            status, isolates, message = _decode_probe_line(result_lines[-1])
        except ValueError as exc:
            message = f"the public-action probe's result line is malformed: {exc}"

    return {
        "status": status,
        "isolates": isolates,
        "message": message,
        # The result line stays out: its JSON can quote Ivy's error, which the
        # unanchored diagnostic patterns would read with the marker as a file.
        "diagnostics": parse_ivy_output("\n".join(output)),
        "duration_seconds": round(result.duration, 2),
        "raw_output_tail": "\n".join(output[-_PROBE_TAIL_LINES:]).strip(),
    }


def _decode_probe_line(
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
                f"isolate {name!r} is not {{actions, skipped, skip_detail, error}}"
            )
        actions, skipped = entry["actions"], entry["skipped"]
        skip_detail, error = entry["skip_detail"], entry["error"]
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
        if (skipped is not None or error is not None) and actions:
            raise ValueError(
                f"isolate {name!r}: a skipped or failed isolate lists actions"
            )
        if skipped is not None and error is not None:
            raise ValueError(f"isolate {name!r}: both skipped and failed")
        isolates[name] = dict(entry)
    return status, isolates, None


def _ivy_entry_command(module: str, function: str) -> list[str]:
    """Build the argv that runs Ivy's ``ivy.<module>.<function>`` entry point.

    Args:
        module: Submodule of ``ivy`` holding the entry (e.g. ``"ivy_check"``).
        function: Entry function in that module (e.g. ``"main"``).

    Returns:
        ``[sys.executable, "-c", <prelude>]``; append the tool's arguments.
    """
    # Map #9's ruling 25: the subprocess must share the in-process interpreter,
    # so never the PATH's console script. Never `-m` either: running the module
    # as `__main__` imports it a second time and registers Ivy's `Parameter`s
    # twice.
    return [
        sys.executable,
        "-c",
        f"import sys; from ivy.{module} import {function}; sys.exit({function}())",
    ]


def _staging_failed_response(staging: LibraryStaging, target: str) -> dict[str, Any]:
    """``run_ivy_compile``'s result when library staging refused or failed.

    The compiler never ran, so there is no output, no diagnostic and no exit
    message; ``staging_failed`` carries the cause, which ``ivy_compile`` reads
    as ERROR ``staging_failed``.
    """
    response: dict[str, Any] = {
        "success": False,
        "diagnostics": [],
        "diagnostic_count": 0,
        "error_summary": f"staging failed: {staging.failure}",
        "raw_output": "",
        "target": target,
        "duration_seconds": 0.0,
        "exit_message": "",
        "staging_failed": staging.failure,
    }
    if staging.warnings:
        response["staging_warnings"] = staging.warnings
    return response


async def run_ivy_compile(
    filepath: str,
    workspace_root: str,
    target: str = "test",
    isolate: str | None = None,
    staging_dir: str | None = None,
    timeout: float = 300.0,
    resolver: Any | None = None,
) -> dict[str, Any]:
    """Run ivyc and return compilation result with structured diagnostics.

    Args:
        filepath: The ``.ivy`` file to compile.
        workspace_root: The caller's workspace root; a staging warning says
            so when the root ``target=test`` stages from falls outside it.
        target: Ivy's ``target=``.
        isolate: Ivy's ``isolate=``; None compiles every isolate.
        staging_dir: The flat staging root, or None.
        timeout: Wall-clock seconds before the run is killed.
        resolver: The workspace's ``IncludeResolver``, or None.

    Returns:
        ``success``, ``diagnostics``, ``diagnostic_count``, ``error_summary``,
        ``raw_output``, ``target``, ``duration_seconds`` and ``exit_message``,
        how the process ended as the subprocess runner words it (``OK``,
        ``Exit code N``, ``Timed out after Ns``); plus ``timed_out: True`` when
        the run hit *timeout*, and ``staging_warnings`` when staging went
        wrong. When library staging refused or failed, the compiler never
        ran: ``success`` is False, ``diagnostics`` is empty, and
        ``staging_failed`` holds the cause and the paths. The exit message
        is not named ``message``: a failed result carrying a ``message``
        reads as an error envelope rather than a compile result.
    """
    with timed_phase(
        log,
        category=LogCategory.PERFORMANCE,
        phase="verification",
        name="ivyc",
        channel="tool",
        payload={"filepath": filepath, "target": target, "isolate": isolate},
    ):
        resolved = resolve_staging_path(filepath, staging_dir, resolver=resolver)
        cwd = os.path.dirname(resolved)
        os.makedirs(os.path.join(cwd, "build"), exist_ok=True)

        # Build Z3DIR-aware environment
        env = None
        z3_dir = detect_z3_dir()
        if z3_dir:
            env = {**os.environ, "Z3DIR": z3_dir}

        cmd = [*_ivy_entry_command("ivy_to_cpp", "ivyc"), f"target={target}"]
        if isolate:
            cmd.append(f"isolate={isolate}")
        cmd.append(os.path.basename(resolved))

        # Library staging, for target=test only. Every way it goes quietly
        # wrong is returned on the result (ticket 12 R6); a refusal or a failed
        # copy means the compiler never runs (Engine Landing 380).
        staging = (
            stage_library(filepath, ivy_stdlib_dir(), workspace_root)
            if target == "test"
            else LibraryStaging()
        )
        if staging.failure is None:
            try:
                result = await run_ivy_subprocess(
                    cmd, name="ivyc", timeout=timeout, cwd=cwd, env=env
                )
            finally:
                staging.remove()
            raw_output = "\n".join(result.output_lines).strip()
            diagnostics = parse_ivy_output(raw_output)

    if staging.failure is not None:
        response = _staging_failed_response(staging, target)
        _log_compiled(filepath, target, isolate, response)
        return response
    staging_warnings = staging.warnings
    response = {
        "success": result.success
        and not any(d["severity"] == "error" for d in diagnostics),
        "diagnostics": diagnostics,
        "diagnostic_count": len(diagnostics),
        "error_summary": extract_error_summary(raw_output, diagnostics),
        "raw_output": raw_output,
        "target": target,
        "duration_seconds": round(result.duration, 2),
        "exit_message": result.message,
    }
    if "Timed out" in result.message:
        response["timed_out"] = True
    if staging_warnings:
        # On the result, not only in the log: a `log.warning` reaches neither the
        # caller nor the model (ticket 12 R6). Folded into `error_summary` too,
        # because that is the field a failed compile is read through -- and a
        # staging problem is usually *why* it failed.
        response["staging_warnings"] = staging_warnings
        joined = "; ".join(staging_warnings)
        existing = response["error_summary"]
        response["error_summary"] = (
            f"{existing} (staging: {joined})" if existing else f"staging: {joined}"
        )
    _log_compiled(filepath, target, isolate, response)
    return response


def _log_compiled(
    filepath: str, target: str, isolate: str | None, response: dict[str, Any]
) -> None:
    log_phase(
        log,
        category=LogCategory.DIAGNOSTIC,
        phase="verification",
        message="ivyc completed",
        data={
            "filepath": filepath,
            "target": target,
            "isolate": isolate,
            "success": response["success"],
            "diagnostic_count": response["diagnostic_count"],
        },
        level=logging.INFO,
    )


async def run_ivy_show(
    filepath: str,
    isolate: str | None = None,
    staging_dir: str | None = None,
    timeout: float = 30.0,
    resolver: Any | None = None,
    coi: bool = True,
) -> dict[str, Any]:
    """Run ivy_show and return model info with structured diagnostics."""
    with timed_phase(
        log,
        category=LogCategory.PERFORMANCE,
        phase="verification",
        name="ivy_show",
        channel="tool",
        payload={"filepath": filepath, "isolate": isolate, "coi": coi},
    ):
        resolved = resolve_staging_path(filepath, staging_dir, resolver=resolver)
        cwd = os.path.dirname(resolved)
        cmd = _ivy_entry_command("ivy_show", "main")
        if not coi:
            cmd.append("coi=false")
        if isolate:
            cmd.append(f"isolate={isolate}")
        cmd.append(os.path.basename(resolved))

        result = await run_ivy_subprocess(
            cmd,
            name="ivy_show",
            timeout=timeout,
            cwd=cwd,
            use_semaphore=False,
        )
        raw_output = "\n".join(result.output_lines).strip()
        diagnostics = parse_ivy_output(raw_output)

    response = {
        "success": result.success
        and not any(d["severity"] == "error" for d in diagnostics),
        "diagnostics": diagnostics,
        "diagnostic_count": len(diagnostics),
        "error_summary": extract_error_summary(raw_output, diagnostics),
        "raw_output": raw_output,
        "duration_seconds": round(result.duration, 2),
    }
    log_phase(
        log,
        category=LogCategory.DIAGNOSTIC,
        phase="verification",
        message="ivy_show completed",
        data={
            "filepath": filepath,
            "isolate": isolate,
            "success": response["success"],
            "diagnostic_count": response["diagnostic_count"],
        },
        level=logging.INFO,
    )
    return response
