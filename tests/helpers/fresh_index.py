"""A stored index that describes a protocol's files as they stand on disk."""

from __future__ import annotations

import json
import os
from pathlib import Path

from ivy_lsp.lsp.index_builder import INDEX_FORMAT_VERSION, IndexBuilder


def write_fresh_index(root: Path, protocol: str) -> None:
    """Write *protocol*'s index manifest, so that its index reads fresh.

    The index holds the manifest alone, over the files directly in the
    protocol's folder.

    Args:
        root: The workspace root.
        protocol: The folder's name under ``protocol-testing/``.
    """
    proto_dir = root / "protocol-testing" / protocol
    index_dir = proto_dir / ".ivy-index"
    index_dir.mkdir()
    files = {
        p.name: {"mtime": os.path.getmtime(p), "size": p.stat().st_size}
        for p in proto_dir.glob("*.ivy")
    }
    (index_dir / "manifest.json").write_text(
        json.dumps(
            {"version": INDEX_FORMAT_VERSION, "protocol": protocol, "files": files}
        )
    )
    assert IndexBuilder(str(root), None).check_status(str(proto_dir))["status"] == (
        "fresh"
    )
