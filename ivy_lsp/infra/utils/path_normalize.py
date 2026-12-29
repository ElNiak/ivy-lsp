"""Path normalization for consistent path handling across MCP/LSP tools."""

import os
from typing import Dict


def remap_node_id(node_id: str, file: str, name: str) -> str:
    """Rename the file that a node's ID opens with.

    A requirement's ID is ``filepath:line:n``, a property's ``filepath:line``. The
    file is given and not read from the ID, as a path can hold a colon too.

    Args:
        node_id: The node's ID.
        file: The node's file, as the ID names it.
        name: The file's new name.

    Returns:
        The ID with the new name, or *node_id* itself when it does not open with
        *file*: an action's names its protocol.
    """
    if node_id.startswith(f"{file}:"):
        return name + node_id[len(file) :]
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
