"""Utility functions for the Ivy LSP server."""

import os
from urllib.parse import unquote, urlparse


def path_as_written(uri: str) -> str:
    """Convert a ``file://`` URI to the path it names, as the client writes it.

    Handles percent-encoded characters (e.g. spaces as ``%20``) and
    the optional authority component.  Falls back to simple prefix
    stripping for non-``file`` schemes or malformed URIs.

    Args:
        uri: The URI.

    Returns:
        The path. A folder link in it stays, so it serves for what the client is
        told, not for a question to the index (:func:`uri_to_path`).
    """
    parsed = urlparse(uri)
    if parsed.scheme == "file":
        return unquote(parsed.path)
    # Fallback for unexpected schemes — best-effort.
    return uri.replace("file://", "")


def uri_to_path(uri: str) -> str:
    """Convert a ``file://`` URI to the real path of the file it names.

    The index, the semantic model and the unsaved overlay know a file by its
    real path. A client that opened the workspace through a link writes another
    path for the same file.

    Args:
        uri: The URI.

    Returns:
        The path with its links followed; what :func:`path_as_written` returns
        when the URI's scheme is not ``file``.
    """
    path = path_as_written(uri)
    return os.path.realpath(path) if urlparse(uri).scheme == "file" else path
