"""The staging policy: the path a file is opened through when Ivy reads it.

It is called by:
- core/ivy_run.py (every Ivy run, the editor's and the MCP tools')
- core/compilation/compiler_manager.py (the Tier-3 compile)
"""

from __future__ import annotations

import contextlib
import os
from typing import Any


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

    - **Layered workspace** (the resolver's ``file_to_layer`` is non-empty,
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
    do. When the resolver has a ``staging_lock``, the maps are read under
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
        lock = getattr(resolver, "staging_lock", None)
        layer_id = layer_dir = None
        with lock if lock is not None else contextlib.nullcontext():
            file_to_layer = getattr(resolver, "file_to_layer", None) or {}
            layered = bool(file_to_layer)
            if layered:
                layer_id = file_to_layer.get(real)
            if layer_id is not None:
                partition_staging = getattr(resolver, "partition_staging", None) or {}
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
