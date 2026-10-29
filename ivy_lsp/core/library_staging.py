"""Library staging: a test compile's workspace layer, copied into Ivy's include folder.

**Library staging** copies the ``.ivy`` files of a test's workspace layer into
Ivy's standard library folder for the length of one ``target=test`` compile, so
the compiler finds them by name; it never overwrites or removes a file it did
not copy. Both compilers that stage go through :func:`stage_library`:
``run_ivy_compile`` (the MCP ``ivy_compile``) and ``IvyRunner.compile`` (the
Language Server's ``ivy/compile``). It is not the staging folder, the server's
folder of links a run's working directory sits in (``resolve_staging_path``).

The rules are Engine Landing 372's, landed by 380:

- a layer stages the union of its include paths, minus the marker's
  ``exclude_paths`` (R2); never the paths' common ancestor, which in
  panther_ivy's ``scaffolds`` layer reached all of ``protocol-testing/``;
- a file in no layer of a marker that declares layers or include paths stages
  nothing (R1); before 380 it staged the bare workspace root, which is how
  ``test/``'s 290 files reached Ivy's include folder and stayed there;
- a basename that would replace a file with different bytes refuses the
  compile, naming both paths (R3); identical bytes are no collision;
- a refusal or an OS error removes every file the run copied, and the
  compiler never runs (R4, R7): the caller reports ERROR ``staging_failed``.

The include folder is a parameter: each caller resolves it with its own
module's ``ivy_stdlib_dir``, which is where tests stand in a folder of their
own. No lock guards the shared folder (Engine Landing 381's question).
"""

from __future__ import annotations

import glob
import logging
import os
import shutil
from dataclasses import dataclass, field

from ivy_lsp.core.indexer.include_resolver import is_excluded_path
from ivy_lsp.core.workspace.detection import (
    _IVYWORKSPACE_FILENAME,
    detect_ivy_workspace,
)

log = logging.getLogger(__name__)


@dataclass
class LibraryStaging:
    """What one compile's library staging did.

    Attributes:
        copied: The files this run created in the include folder, which
            :meth:`remove` removes. Never a file that was already there.
        warnings: Each way staging went quietly wrong, for the result's
            ``staging_warnings``: staging nothing makes a compile fail later
            with missing includes that read like a model defect.
        failure: Why staging refused or failed, naming the cause and the paths;
            None when it succeeded. On a failure every copy is already removed
            and the compiler must not run.
    """

    copied: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    failure: str | None = None

    def remove(self) -> None:
        """Remove every file this run copied; a file that will not go is logged."""
        for path in self.copied:
            try:
                os.remove(path)
            except OSError as exc:
                log.warning("Could not remove the staged file %s: %s", path, exc)
        self.copied = []


@dataclass(frozen=True)
class _Scope:
    """The directories one compile stages, and the exclusions that apply.

    Attributes:
        root: The workspace root ``exclude_paths`` are relative to.
        directories: The directories whose ``.ivy`` files are staged; empty for
            a file in no layer.
        exclude_paths: The marker's excluded paths, relative to *root*.
    """

    root: str
    directories: list[str]
    exclude_paths: list[str]


class _Refused(Exception):
    """A collision staging refuses (R3); its message names both paths."""


def stage_library(
    filepath: str, include_dir: str | None, workspace_root: str
) -> LibraryStaging:
    """Copy the layer of *filepath* into *include_dir* for one test compile.

    Args:
        filepath: The ``.ivy`` file about to be compiled.
        include_dir: Ivy's standard library folder, as the caller's
            ``ivy_stdlib_dir`` resolves it; None when it could not be located.
        workspace_root: The caller's workspace root; a warning says so when a
            staged directory falls outside it.

    Returns:
        The staging. When its ``failure`` is set, nothing it copied remains and
        the compile must not run; else the caller runs the compile and then
        calls its ``remove``.
    """
    staging = LibraryStaging()
    scope = _library_scope(filepath, staging.warnings)
    if scope is None:
        return staging
    if not (include_dir and os.path.isdir(include_dir)):
        staging.warnings.append(
            "Ivy's include directory could not be located; "
            "no workspace files were staged"
        )
        return staging
    if not scope.directories:
        return staging
    divergence = _containment_warning(scope.directories, workspace_root)
    if divergence is not None:
        staging.warnings.append(divergence)
    reused = 0
    try:
        by_name = _files_by_name(scope)
        reused = _copy_each(by_name, include_dir, staging.copied)
    except _Refused as exc:
        staging.failure = str(exc)
    except OSError as exc:
        staging.failure = f"copying the layer into {include_dir} failed: {exc}"
    if staging.failure is not None:
        staging.remove()
        return staging
    if not staging.copied and not reused:
        staging.warnings.append(
            f"staged 0 .ivy files from {', '.join(scope.directories)}"
        )
    return staging


def _library_scope(filepath: str, warnings: list[str]) -> _Scope | None:
    """Resolve what to stage for *filepath*, through the canonical resolver.

    Returns:
        The scope; its ``directories`` are empty for a file in no layer (R1).
        None when no workspace was detected: ``detect_ivy_workspace`` never
        returns None, it falls back to the start directory, which would stage
        an arbitrary directory.
    """
    start_dir = os.path.dirname(os.path.realpath(filepath))
    cfg = detect_ivy_workspace(start_dir)
    if cfg.detected_by == "fallback":
        # Detection declined. That is usually "no workspace here". But a marker
        # that exists and fails to PARSE also lands here, and silently staging
        # nothing on a corrupt marker is worse than staging from the directory
        # that declares itself a workspace: the compile would fail later with
        # missing includes that read like a model defect.
        marker_dir = _nearest_marker_dir(start_dir)
        if marker_dir is None:
            warnings.append(
                f"no {_IVYWORKSPACE_FILENAME} found above {filepath}; "
                "no workspace files were staged"
            )
            return None
        message = (
            f"{_IVYWORKSPACE_FILENAME} at {marker_dir} did not parse; "
            "staged from that directory instead of its declared scope"
        )
        log.warning("%s: %s", filepath, message)
        warnings.append(message)
        return _Scope(marker_dir, [marker_dir], [])

    root = os.path.abspath(cfg.workspace_root)
    excludes = [p.rstrip(os.sep) for p in cfg.exclude_paths]

    def _contains(directory: str) -> bool:
        return os.path.commonpath([directory, start_dir]) == directory

    # The LAYER is the unit (R2): quic's layer spans eleven directories, and
    # staging only the one holding the file would stage a partial protocol.
    for layer in cfg.workspace_layers:
        paths = [os.path.abspath(os.path.join(root, p)) for p in layer.include_paths]
        if any(_contains(p) for p in paths):
            return _Scope(root, paths, excludes)
    if not cfg.workspace_layers:
        # Bare include paths, no layers: the one path holding the file.
        for rel in cfg.include_paths:
            candidate = os.path.abspath(os.path.join(root, rel))
            if _contains(candidate):
                return _Scope(root, [candidate], excludes)
    if cfg.workspace_layers or cfg.include_paths:
        marker = cfg.marker_path or f"the {_IVYWORKSPACE_FILENAME} of {root}"
        warnings.append(
            f"{filepath} is in none of its layers or include paths, as {marker} "
            "declares them; no workspace files were staged, so the compile reads "
            "Ivy's standard library alone"
        )
        return _Scope(root, [], excludes)
    # A marker that declares neither: its root is its only declared scope.
    return _Scope(root, [root], excludes)


def _nearest_marker_dir(start_dir: str) -> str | None:
    """Nearest ancestor of *start_dir* holding a ``.ivyworkspace``, or ``None``.

    Presence only -- the contents are not read. This exists solely as the
    corrupt-marker fallback for :func:`_library_scope`; it is **not** a second
    workspace resolver, and nothing else should call it.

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


def _containment_warning(directories: list[str], workspace_root: str) -> str | None:
    """Warn when a staged directory falls outside the caller's workspace root.

    The cross-check ``run_ivy_compile``'s ``workspace_root`` exists for (ticket
    12 R5). **The two roots are computed independently and agree only by
    coincidence**: the caller's is detected once at startup from the CLI root or
    cwd, the staged directories per compile from the file's own directory. A
    marker written without an offset, or a compile of a file outside a marked
    tree, splits them.

    Returns a message, never raises and never blocks: refusing to compile on a
    divergence would be a new failure mode, while a *silent* divergence is the
    one being closed. ``os.path.commonpath`` raises on an empty path, on mixed
    absolute/relative input and across drives, so every failure is read as
    "cannot tell" and stays quiet.

    Args:
        directories: The directories about to be staged.
        workspace_root: The caller's workspace root.

    Returns:
        One message naming every directory outside *workspace_root*, or None.
    """
    if not workspace_root:
        return None
    root = os.path.abspath(workspace_root)
    outside = []
    for directory in directories:
        if not directory:
            continue
        try:
            shared = os.path.commonpath([os.path.abspath(directory), root])
        except ValueError:
            continue
        if shared != root:
            outside.append(directory)
    if not outside:
        return None
    return (
        f"staging root {', '.join(outside)} is outside the workspace root "
        f"{workspace_root}; the two were detected independently and have diverged"
    )


def _files_by_name(scope: _Scope) -> dict[str, str]:
    """The files to stage, by basename, refusing a different-bytes collision.

    The ``_test``/``_tests`` filter is unchanged (R12): a path holding
    ``_tests`` or a basename holding ``_test`` is never staged.

    Raises:
        _Refused: Two files of one basename hold different bytes.
        OSError: A file could not be read to compare it.
    """
    by_name: dict[str, str] = {}
    visited: set[str] = set()
    for directory in scope.directories:
        found = glob.glob(os.path.join(directory, "**", "*.ivy"), recursive=True)
        for path in sorted(os.path.abspath(p) for p in found):
            if path in visited or not os.path.isfile(path):
                continue
            visited.add(path)
            if "_tests" in path or "_test" in os.path.basename(path):
                continue
            if is_excluded_path(os.path.relpath(path, scope.root), scope.exclude_paths):
                continue
            name = os.path.basename(path)
            first = by_name.setdefault(name, path)
            if first != path and not _same_bytes(first, path):
                raise _Refused(
                    f"{name} has different bytes in {first} and {path}; "
                    "one name can be staged only once"
                )
    return dict(sorted(by_name.items()))


def _copy_each(by_name: dict[str, str], include_dir: str, copied: list[str]) -> int:
    """Copy each file into *include_dir*, appending each created file to *copied*.

    A file is created exclusively, so a file already there is never replaced:
    one with the same bytes is used as it is and never removed by this run, and
    one with different bytes refuses (R3).

    Returns:
        How many files already there were used as they are.

    Raises:
        _Refused: A file already in the folder holds different bytes.
        OSError: A copy failed; the partly written file is removed first.
    """
    reused = 0
    for name, source in by_name.items():
        dest = os.path.join(include_dir, name)
        if _copy_new(source, dest):
            copied.append(dest)
        elif _same_bytes(source, dest):
            reused += 1
        else:
            raise _Refused(
                f"{dest} is already in Ivy's include folder with different bytes "
                f"from {source}; staging never replaces a file it did not copy"
            )
    return reused


def _copy_new(source: str, dest: str) -> bool:
    """Copy *source* to *dest* unless *dest* exists; return whether it was created."""
    with open(source, "rb") as src:
        try:
            out = open(dest, "xb")
        except FileExistsError:
            return False
        try:
            with out:
                shutil.copyfileobj(src, out)
            shutil.copystat(source, dest)
        except BaseException:
            try:
                os.remove(dest)
            except OSError:
                pass
            raise
    return True


def _same_bytes(first: str, second: str) -> bool:
    with open(first, "rb") as a, open(second, "rb") as b:
        return a.read() == b.read()
