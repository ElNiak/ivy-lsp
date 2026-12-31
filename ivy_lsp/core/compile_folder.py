"""Compile folders: a fresh folder of links for one compile, removed when it ends.

A **compile folder** mirrors the folder a compile opens its file through -- the
server's layer folder, its flat root, or the file's own folder, as
:func:`ivy_lsp.core.verification.staging_target_for` picks it: one link per
entry but a library of Z3, to the entry's real path, and an empty ``build/``. The
compiler runs there and writes its C++ and its binary into that ``build/``; the folder
goes when the compile ends, whatever ends it. So no compile writes Ivy's include
folder or the model tree, two compiles of one file never share a folder, and a
relink of the layer folders while a compile runs changes nothing it reads.
``CONTEXT.md`` holds the term.

A folder lives in the server's staging root, under ``compile/``, so the sweep
that removes a dead server's staging root takes any folder a killed compile
left there. With no staging root it lives in the system's temporary folder.

A file the workspace marker puts in a layer compiles only through that
layer's folder. When the server has none linking it -- its layer folders are
not built yet, or its layer folder does not link the file -- the compile is
refused and nothing is made. A file a marker's ``exclude_paths`` or the
walk's pruned folder names keep out of every walk is a file in no layer.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from dataclasses import dataclass
from typing import Any

from ivy_lsp.core.workspace.detection import detect_ivy_workspace
from ivy_lsp.infra.observability import get_logger
from ivy_lsp.infra.utils.folder_exclusion import excluded_folder

log = get_logger(__name__)

# The folder of compile folders inside a staging root. No include can name it:
# Ivy opens a module as ``<name>.ivy``.
_CONTAINER = "compile"

# A compile folder's name prefix in the temporary folder, when there is no
# staging root. Not ``ivy-lsp-compile-``, the Tier-3 worker's scratch folder.
_TEMP_PREFIX = "ivy-compile-folder-"

# The one entry a compile folder makes rather than links: Ivy writes its
# output there.
_BUILD = "build"


@dataclass
class CompileFolder:
    """One compile's folder, or why it could not be prepared.

    Attributes:
        path: The folder the compiler runs in; "" when ``failure`` is set.
        entry: The name to hand the compiler: the file's link in ``path``.
        failure: Why no folder was prepared, or None.
    """

    path: str = ""
    entry: str = ""
    failure: str | None = None

    def remove(self) -> None:
        """Remove the folder and its links, never what a link points to.

        Calling it twice is harmless; a failure to remove is logged, never
        raised.
        """
        if not self.path or not os.path.lexists(self.path):
            return

        def _on_error(func, path, exc_info):
            log.warning(
                "Could not remove %s from a compile folder: %s", path, exc_info[1]
            )

        shutil.rmtree(self.path, onerror=_on_error)


def prepare_compile_folder(
    filepath: str,
    picked: str,
    label: str,
    staging_dir: str | None,
    resolver: Any | None,
) -> CompileFolder:
    """Prepare *filepath*'s compile folder, mirroring the folder holding *picked*.

    Args:
        filepath: The file to compile.
        picked: The path :func:`~ivy_lsp.core.verification.staging_target_for`
            picked to open it through.
        label: That pick's label: ``layer:<id>``, ``flat`` or ``source_dir``.
        staging_dir: The server's staging root, or None.
        resolver: The workspace's ``IncludeResolver``, or None.

    Returns:
        The prepared folder. With nothing made, ``failure`` says why instead:
        the workspace marker puts *filepath* in a layer and the server has no
        layer folder linking it, or the folder could not be made or filled.
    """
    if not label.startswith("layer:"):
        layer = _marker_layer(filepath)
        if layer is not None:
            return CompileFolder(failure=_no_layer_folder(filepath, layer, resolver))
    source = os.path.dirname(picked)
    stem = os.path.splitext(os.path.basename(picked))[0]
    if staging_dir and os.path.isdir(staging_dir):
        container, prefix = os.path.join(staging_dir, _CONTAINER), f"{stem}-"
    else:
        container, prefix = tempfile.gettempdir(), f"{_TEMP_PREFIX}{stem}-"
    try:
        os.makedirs(container, exist_ok=True)
        path = tempfile.mkdtemp(prefix=prefix, dir=container)
    except OSError as exc:
        return CompileFolder(
            failure=f"the compile folder could not be made in {container}: {exc}"
        )
    folder = CompileFolder(path=path, entry=os.path.basename(picked))
    own = os.path.realpath(container)
    try:
        for item in os.scandir(source):
            target = os.path.realpath(item.path)
            if item.name == _BUILD or target == own:
                continue
            # The compiler asks Z3's package in a process of its own, which would load
            # this file: it looks in the current folder first.
            if item.name.casefold().startswith("libz3."):
                continue
            os.symlink(target, os.path.join(path, item.name))
        os.mkdir(os.path.join(path, _BUILD))
    except OSError as exc:
        folder.remove()
        return CompileFolder(
            failure=f"linking {source} into the compile folder {path} failed: {exc}"
        )
    return folder


def _marker_layer(filepath: str) -> str | None:
    """Name the layer the workspace marker puts *filepath* in, or None.

    None as well for a file that any marker's ``exclude_paths`` or the walk's
    pruned folder names keep out of every walk: such a file is in no layer.
    """
    real = os.path.realpath(filepath)
    start_dir = os.path.dirname(real)
    cfg = detect_ivy_workspace(start_dir)
    if cfg.detected_by == "fallback" or not cfg.workspace_layers:
        return None
    root = os.path.realpath(cfg.workspace_root)
    walk_roots = [rel for layer in cfg.workspace_layers for rel in layer.include_paths]
    for layer in cfg.workspace_layers:
        for rel in layer.include_paths:
            top = os.path.realpath(os.path.join(root, rel))
            if os.path.commonpath([top, start_dir]) != top:
                continue
            if excluded_folder(real, root, walk_roots, cfg.exclude_paths) is not None:
                return None
            return layer.id
    return None


def _no_layer_folder(filepath: str, layer: str, resolver: Any | None) -> str:
    """Say why a file in *layer* has no layer folder to compile through."""
    built = getattr(resolver, "partition_staging", None) or {}
    if built.get(layer):
        return f"the layer folder for {layer} does not link {filepath}"
    return (
        f"the server's layer folders are not built yet: {filepath} is in layer "
        f"{layer}"
    )
