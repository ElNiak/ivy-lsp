"""Shared hashing utilities for index validation."""

import hashlib
from typing import Optional


def file_sha256(filepath: str) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def content_unchanged(filepath: str, cached_sha256: Optional[str]) -> bool:
    """Report whether *filepath* still hashes to *cached_sha256*.

    Used by the two staleness surfaces to settle a disagreement that mtime
    alone gets wrong: a file can be rewritten with byte-identical content, which
    moves its mtime without changing what the index describes.

    Args:
        filepath: Absolute path to the file to digest.
        cached_sha256: The digest recorded in the index manifest, if any.

    Returns:
        True only when a digest was recorded and the file still matches it.
        A missing digest returns False so the caller falls back to its own
        cheaper check rather than assuming the file is unchanged; an unreadable
        file does the same.
    """
    if not cached_sha256:
        return False
    try:
        return file_sha256(filepath) == cached_sha256
    except OSError:
        return False
