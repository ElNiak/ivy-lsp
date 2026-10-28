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
import glob
import json
import logging
import os
import shutil
import sys
from typing import Any

from ivy_lsp.core import public_action_probe
from ivy_lsp.core.environment import detect_z3_dir, ivy_stdlib_dir
from ivy_lsp.core.workspace.detection import (
    _IVYWORKSPACE_FILENAME,
    detect_ivy_workspace,
)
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


def _nearest_marker_dir(start_dir: str) -> str | None:
    """Nearest ancestor of *start_dir* holding a ``.ivyworkspace``, or ``None``.

    Presence only -- the contents are not read. This exists solely as the
    corrupt-marker fallback for :func:`_find_staging_root`; it is **not** a
    second workspace resolver, and nothing else should call it.

    **Capped at 10 ancestors** (ticket 12 R4). Every real marker sits far nearer
    than that, and an unbounded walk would escape the project on a path with no
    marker at all.
    """
    current = os.path.abspath(start_dir)
    for _ in range(10):
        if os.path.isfile(os.path.join(current, _IVYWORKSPACE_FILENAME)):
            return current
        parent = os.path.dirname(current)
        if parent == current:
            break
        current = parent
    return None


def _containment_warning(staging_root: str, workspace_root: str) -> str | None:
    """Warn when the staging root falls outside the caller's workspace root.

    The cross-check ``run_ivy_compile``'s ``workspace_root`` parameter exists for
    (ticket 12 R5). It was a dead parameter on all three ``run_ivy_*`` functions;
    the other two lost it, this one earned a job.

    **The two roots are computed independently and agree only by coincidence.**
    The caller's ``workspace_root`` is detected once at startup from the CLI root
    or cwd; :func:`_find_staging_root` calls ``detect_ivy_workspace`` per compile
    from the *file's own* directory. Every protocol marker's
    ``workspace_root_offset: "../.."`` happens to land on the same root the
    startup heuristic finds -- but a marker written without an offset, or a
    compile of a file outside a marked tree, splits them, and staging would then
    copy from outside the workspace the caller believes it is in.

    Returns a message, never raises and never blocks: refusing to compile on a
    divergence would be a new failure mode, while a *silent* divergence is the
    one being closed. ``os.path.commonpath`` raises on an empty path, on mixed
    absolute/relative input and across drives, so every failure is read as
    "cannot tell" and stays quiet.
    """
    if not staging_root or not workspace_root:
        return None
    try:
        shared = os.path.commonpath(
            [os.path.abspath(staging_root), os.path.abspath(workspace_root)]
        )
    except ValueError:
        return None
    if shared == os.path.abspath(workspace_root):
        return None
    return (
        f"staging root {staging_root} is outside the workspace root "
        f"{workspace_root}; the two were detected independently and have diverged"
    )


def _find_staging_root(filepath: str, warnings: list[str] | None = None) -> str | None:
    """Resolve the directory whose ``.ivy`` files should be staged for *filepath*.

    **Not a workspace root, and deliberately not named one** (ticket 12 R2). It
    returns a *protocol subtree* -- the common ancestor of the matching workspace
    layer. It was called ``_find_workspace_root`` until 2026-09-10, which was the
    defect the ticket opened on: the name promised a workspace root and the body
    computed something else, and the rename got more urgent once it began
    returning a layer ancestor rather than a marker directory.

    Delegates to :func:`detect_ivy_workspace`, the canonical resolver, and
    returns ``workspace_root`` **joined with the matching layer** -- never the
    bare root.

    Ruled 2026-09-10 (harness-consolidation ticket 12; hybrid amendment). The old
    body walked up for the nearest ``.ivyworkspace`` independently, which answered
    a different question from the canonical resolver and had no git-worktree
    handling. On the live corpus the two disagreed: it returned
    ``.../protocol-testing/bgp`` while ``detect_ivy_workspace`` returns the repo
    root plus ``include_paths=['protocol-testing/bgp']`` -- because a protocol
    marker carries ``workspace_root_offset: "../.."`` and re-roots itself.

    Args:
        filepath: The file about to be compiled.
        warnings: Optional sink. Staging problems are appended here so the caller
            can surface them on its result -- a ``log.warning`` does not reach the
            caller or the model, which is the channel this map has repeatedly
            found insufficient (ticket 12 R6).

    **The join is load-bearing.** The one caller feeds this to
    :func:`_stage_workspace_files`, which globs ``**/*.ivy`` and flattens by
    basename into Ivy's *shared* include directory. Measured on the corpus:
    the scoped path stages 40 files for bgp, the bare workspace root stages 417
    of which 127 are silently overwritten by same-named files from other
    protocols.

    Returns:
        The scoped workspace directory, or ``None`` when no workspace was
        actually detected. ``None`` is preserved deliberately: the caller skips
        staging on it, and ``detect_ivy_workspace`` never returns ``None`` --
        it falls back to *start_dir*, which would stage an arbitrary directory.
    """
    start_dir = os.path.dirname(os.path.abspath(filepath))
    cfg = detect_ivy_workspace(start_dir)
    if cfg.detected_by == "fallback":
        # Detection declined. That is usually "no workspace here" -> None. But a
        # marker that exists and fails to PARSE also lands here, and silently
        # skipping staging on a corrupt marker is worse than staging from the
        # directory that declares itself a workspace: the caller's `if ws_root`
        # guard makes the skip invisible, and the compile then fails later with
        # missing includes that read like a model defect.
        marker_dir = _nearest_marker_dir(start_dir)
        if marker_dir is not None:
            message = (
                f"{_IVYWORKSPACE_FILENAME} at {marker_dir} did not parse; "
                "staged from that directory instead of its declared scope"
            )
            log.warning("%s: %s", filepath, message)
            if warnings is not None:
                warnings.append(message)
            return marker_dir
        return None

    root = os.path.abspath(cfg.workspace_root)

    def _contains(directory: str) -> bool:
        return os.path.commonpath([directory, start_dir]) == directory

    # The LAYER is the unit, not the individual include path. A protocol is
    # frequently declared as several include paths -- quic's layer spans
    # quic_stack, quic_utils, tls_stack, quic_shims, quic_config and
    # quic_entities -- so selecting only the path containing the file stages a
    # PARTIAL protocol and the compile then fails on the siblings. Measured:
    # picking the single path drops quic from 91 staged files to 16 and apt from
    # 222 to 23. Take the layer's common ancestor instead, which reproduces the
    # pre-delegation answer exactly.
    for layer in cfg.workspace_layers:
        paths = [os.path.abspath(os.path.join(root, p)) for p in layer.include_paths]
        if paths and any(_contains(p) for p in paths):
            return paths[0] if len(paths) == 1 else os.path.commonpath(paths)

    # No layers (a marker may declare bare `include_paths`): fall back to the
    # single scoped path containing the file, then to the root.
    for rel in cfg.include_paths:
        candidate = os.path.abspath(os.path.join(root, rel))
        if _contains(candidate):
            return candidate
    return root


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


def _stage_workspace_files(workspace_root: str, include_dir: str) -> list[str]:
    """Copy all .ivy files from workspace subdirectories into include_dir.

    Returns list of absolute paths of staged files (for cleanup).
    """
    staged: list[str] = []
    for ivy_file in glob.glob(
        os.path.join(workspace_root, "**", "*.ivy"), recursive=True
    ):
        if "_tests" in ivy_file or "_test" in os.path.basename(ivy_file):
            continue
        dest = os.path.join(include_dir, os.path.basename(ivy_file))
        shutil.copy2(ivy_file, dest)
        staged.append(dest)
    return staged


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
        wrong. The exit message is not named ``message``: a failed result
        carrying a ``message`` reads as an error envelope rather than a
        compile result.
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

        # Stage workspace files into Ivy's include dir for target=test.
        #
        # Every way this can go quietly wrong is collected and returned on the
        # result (ticket 12 R6). Staging *nothing* is the dangerous mode: the
        # `if ws_root` guard below makes it invisible, and the compile then fails
        # with missing includes that read like a model defect.
        staged_files: list[str] = []
        staging_warnings: list[str] = []
        if target == "test":
            ws_root = _find_staging_root(filepath, warnings=staging_warnings)
            include_dir = ivy_stdlib_dir()
            if ws_root is None:
                staging_warnings.append(
                    f"no {_IVYWORKSPACE_FILENAME} found above {filepath}; "
                    "no workspace files were staged"
                )
            elif not (include_dir and os.path.isdir(include_dir)):
                staging_warnings.append(
                    "Ivy's include directory could not be located; "
                    "no workspace files were staged"
                )
            else:
                divergence = _containment_warning(ws_root, workspace_root)
                if divergence is not None:
                    staging_warnings.append(divergence)
                staged_files = _stage_workspace_files(ws_root, include_dir)
                if not staged_files:
                    staging_warnings.append(f"staged 0 .ivy files from {ws_root}")

        # Build Z3DIR-aware environment
        env = None
        z3_dir = detect_z3_dir()
        if z3_dir:
            env = {**os.environ, "Z3DIR": z3_dir}

        cmd = [*_ivy_entry_command("ivy_to_cpp", "ivyc"), f"target={target}"]
        if isolate:
            cmd.append(f"isolate={isolate}")
        cmd.append(os.path.basename(resolved))

        try:
            result = await run_ivy_subprocess(
                cmd, name="ivyc", timeout=timeout, cwd=cwd, env=env
            )
        finally:
            for f in staged_files:
                try:
                    os.remove(f)
                except OSError:
                    pass
        raw_output = "\n".join(result.output_lines).strip()
        diagnostics = parse_ivy_output(raw_output)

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
    return response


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
