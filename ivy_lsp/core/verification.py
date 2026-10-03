"""Shared verification functions for both LSP and MCP code paths.

These functions encapsulate staging-dir resolution, auto-isolate detection,
and subprocess execution. They are called by:
- features/commands.py (LSP handlers)
- mcp_server.py (MCP tool handlers)
"""

from __future__ import annotations

import contextlib
import glob
import logging
import os
import shutil
import sys
from typing import Any

from ivy_lsp.core.environment import detect_z3_dir, ivy_stdlib_dir
from ivy_lsp.core.workspace.detection import (
    _IVYWORKSPACE_FILENAME,
    detect_ivy_workspace,
)
from ivy_lsp.infra.observability import LogCategory, log_phase, timed_phase
from ivy_lsp.infra.utils.async_subprocess import run_ivy_subprocess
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


def detect_isolates_for_file(
    symbols: list[dict[str, Any]] | None = None,
) -> list[str]:
    """Detect available isolates from a symbol list.

    If symbols are provided (from an indexer), extract isolate names.
    Otherwise returns empty list.
    """
    if not symbols:
        return []
    return [s["name"] for s in symbols if s.get("kind") in ("isolate", "extract")]


async def run_ivy_check(
    filepath: str,
    isolate: str | None = None,
    staging_dir: str | None = None,
    timeout: float = 120.0,
    resolver: Any | None = None,
) -> dict[str, Any]:
    """Run ivy_check and return structured diagnostics.

    If staging_dir is provided, resolves the filepath through it
    so that include resolution works correctly.
    """
    with timed_phase(
        log,
        category=LogCategory.PERFORMANCE,
        phase="verification",
        name="ivy_check",
        channel="tool",
        payload={"filepath": filepath, "isolate": isolate},
    ):
        resolved = resolve_staging_path(filepath, staging_dir, resolver=resolver)
        cwd = os.path.dirname(resolved)
        cmd = _ivy_entry_command("ivy_check", "main")
        if isolate:
            cmd.append(f"isolate={isolate}")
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
            "success": response["success"],
            "diagnostic_count": response["diagnostic_count"],
        },
        level=logging.INFO,
    )
    return response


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
    """Run ivyc and return compilation result with structured diagnostics."""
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
    }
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
