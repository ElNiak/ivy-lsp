"""Which names a protocol can have, and which protocol a path names.

The Language Server, the index build and the MCP tools all ask here. The module needs
nothing beside the standard library, so an installation without the optional extra
``mcp`` has it too.
"""

from __future__ import annotations

import re

_IDENTIFIER = re.compile(r"[A-Za-z0-9_-]+")

_KNOWN_PROTOCOLS = frozenset({"bgp", "quic", "tls", "http", "dns", "tcp"})


def identifier_problem(argument: str, value: str | None) -> str | None:
    """Say why *value* is not a protocol identifier, or ``None`` when it is.

    A protocol identifier (``protocol``, ``iut_name``, ``reference_protocol``)
    is joined into a filesystem path, so the whole value must match
    ``[A-Za-z0-9_-]+``: no separator, no dot, no whitespace, not empty. The
    text names the argument and never quotes the value.

    Args:
        argument: The tool argument's name, as the caller knows it.
        value: The value to check.

    Returns:
        The refusal text, or ``None`` for an identifier.
    """
    if isinstance(value, str) and _IDENTIFIER.fullmatch(value):
        return None
    return (
        f"Invalid '{argument}': it must be a bare identifier of letters, "
        "digits, '_' and '-' (no path separators, dots or spaces)."
    )


def infer_protocol_from_path(path: str) -> str | None:
    """Infer protocol name from a path under ``protocol-testing/``.

    For ``protocol-testing/bgp/bgp_stack/foo.ivy`` returns ``"bgp"``.
    For ``bgp/bgp_tests/speaker_tests/test.ivy`` returns ``"bgp"``
    (fallback: first component must be a known protocol name).
    Returns None if the protocol cannot be determined.
    """
    parts = path.replace("\\", "/").split("/")
    try:
        idx = parts.index("protocol-testing")
        # A file that stands directly in protocol-testing/ is in no protocol.
        if idx + 1 < len(parts) and not parts[idx + 1].endswith(".ivy"):
            return parts[idx + 1]
    except ValueError:
        pass
    # Fallback: first path component, but only if it's a known protocol
    # to avoid returning nonsense like "tests" or "src".
    if parts and parts[0] in _KNOWN_PROTOCOLS:
        return parts[0]
    return None
