"""A workspace of one bgp test file, and what a verification leaves in it."""

from __future__ import annotations

import json

from ivy_lsp.mcp.tools.verification_cache import (
    INDEX_DIR_NAME,
    RESULT_FINGERPRINTS_FILENAME,
)

BGP_TEST = "protocol-testing/bgp/bgp_tests/t.ivy"


def bgp_workspace(tmp_path):
    """Write ``bgp_tests/t.ivy`` in a new bgp protocol folder.

    Args:
        tmp_path: The workspace root.

    Returns:
        ``(protocol folder, test file)``.
    """
    proto = tmp_path / "protocol-testing" / "bgp"
    (proto / "bgp_tests").mkdir(parents=True)
    src = proto / "bgp_tests" / "t.ivy"
    src.write_text("#lang ivy1.7\n\ntype cid\n")
    return proto, src


def active_bgp_workspace(tmp_path):
    """Make the bgp workspace with a ``refine`` workflow active in it.

    Args:
        tmp_path: The workspace root.

    Returns:
        The protocol's state folder.
    """
    proto, _src = bgp_workspace(tmp_path)
    state = proto / ".panther-ivy"
    state.mkdir()
    (state / "active-workflow").write_text("workflow: refine\nphase: verify\n")
    return state


def ledger_keys(proto):
    """Read the keys of the results' ledger of a protocol.

    Args:
        proto: The protocol folder. Its index folder holds the ledger.

    Returns:
        The keys, in the ledger's order.
    """
    path = proto / INDEX_DIR_NAME / RESULT_FINGERPRINTS_FILENAME
    return [json.loads(line)["key"] for line in path.read_text().splitlines()]
