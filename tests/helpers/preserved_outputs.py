"""The tool outputs preserved under a protocol's folder."""

from __future__ import annotations

import hashlib
from pathlib import Path


def tool_output_store(home: Path) -> Path:
    """Return the folder that *home*'s preserved tool outputs are kept in."""
    return home / ".panther-ivy" / "preserved" / "tool_output"


def preserved_bytes(home: Path, pointer: dict) -> bytes:
    """Read the tool output that a reply's pointer names.

    Args:
        home: The protocol's folder.
        pointer: The reply's pointer.

    Returns:
        The output, its size and its digest checked against the pointer.
    """
    assert pointer["sub_kind"] == "tool_output"
    data = (tool_output_store(home) / pointer["digest"]).read_bytes()
    assert hashlib.sha256(data).hexdigest() == pointer["digest"]
    assert len(data) == pointer["size"]
    return data
