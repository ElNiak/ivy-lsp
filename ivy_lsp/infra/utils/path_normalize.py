"""Path normalization for consistent path handling across MCP/LSP tools."""

import os
from typing import Callable, Dict


def remap_node_id(node_id: str, path_fn: Callable[[str], str]) -> str:
    """Remap the file-path component of a 'filepath:line' node ID.

    Node IDs in the requirement graph use the format ``filepath:line``.
    This applies *path_fn* to the filepath prefix and reassembles the ID.
    Returns *node_id* unchanged when it doesn't contain a ``:``.
    """
    parts = node_id.split(":")
    if len(parts) >= 2:
        parts[0] = path_fn(parts[0])
        return ":".join(parts)
    return node_id


class PathResolver:
    """Single source of truth for path canonicalization within a protocol workspace.

    All internal ivy-lsp components should use this instead of bare
    os.path.abspath() calls to ensure consistent path representation.
    """

    def __init__(self, protocol_dir: str) -> None:
        """Initialize with the protocol directory as the resolution base."""
        self._protocol_dir = os.path.realpath(os.path.abspath(protocol_dir))
        self._canon_cache: Dict[str, str] = {}

    @property
    def protocol_dir(self) -> str:
        """Return the canonical absolute protocol directory."""
        return self._protocol_dir

    def to_absolute(self, rel_path: str) -> str:
        """Convert offline-index relative path to canonical absolute."""
        if os.path.isabs(rel_path):
            return os.path.realpath(rel_path)
        return os.path.realpath(os.path.join(self._protocol_dir, rel_path))

    def canonicalize(self, path: str) -> str:
        """Canonicalize any path (abs or rel) to its resolved absolute form."""
        cached = self._canon_cache.get(path)
        if cached is not None:
            return cached
        result = (
            os.path.realpath(path) if os.path.isabs(path) else self.to_absolute(path)
        )
        self._canon_cache[path] = result
        return result
