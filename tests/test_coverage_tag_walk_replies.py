"""ivy_coverage's matrix, stats and gaps replies, pinned on each branch of the tag walk.

One walk over a reading's RFC tags credits requirements for the matrix, stats and
the model information. These replies were read before the walk was shared and are
kept in ``fixtures/coverage_tag_walk_replies.json``: every branch of the walk shows
in them (an exact tag, a coarse one, a section's named entries, a vacuous trivial
assertion, a tag on the line above its code, a tag naming no requirement, another
RFC's tag, and a protocol folder whose manifests list none). A reply that differs
from its pin is a change to what coverage reports.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tests.helpers.mcp_helpers import extract_text, get_mcp_app

pytestmark = pytest.mark.unit

PINS = Path(__file__).parent / "fixtures" / "coverage_tag_walk_replies.json"

_RFC = {"bgp": "rfc4271", "quic": "rfc9000"}

# Keys whose values follow the reading's moment, not what the walk credits. The
# preserved copy's pointer (its path, digest and size) describes a reply that
# carries the moment's keys and the workspace root's absolute spelling.
_MOMENT_KEYS = frozenset(
    {
        "index_freshness",
        "model_state",
        "_context",
        "timing",
        "preserved_output",
    }
)

CALLS: list[tuple[str, dict[str, Any]]] = [
    (protocol, args)
    for protocol in ("bgp", "quic", "apt")
    for args in (
        {"mode": "matrix", "max_items": 0},
        {"mode": "matrix"},
        {"mode": "stats"},
        {"mode": "gaps", "max_items": 0},
    )
]


def build_workspace(root: Path) -> Path:
    """Write protocol-testing/{bgp,quic,apt} under *root*; apt's manifests list none.

    Returns:
        *root*, the workspace root.
    """
    for protocol, rfc in _RFC.items():
        home = root / "protocol-testing" / protocol
        home.mkdir(parents=True)
        (home / f"{protocol}_requirements.yaml").write_text(
            f"rfc: {rfc.upper()}\n"
            "requirements:\n"
            f"  {rfc}:6.1:open:\n"
            "    text: A speaker MUST open the session before sending.\n"
            "    section: '6.1'\n"
            "    level: MUST\n"
            "    layer: session\n"
            "    testable: true\n"
            "    note: Opening is the first state change.\n"
            f"  {rfc}:6.1:close:\n"
            "    text: A speaker MUST close the session on error.\n"
            "    section: '6.1'\n"
            "    level: MUST\n"
            "    layer: session\n"
            "    testable: true\n"
            "    witness: runtime\n"
            f"  {rfc}:6.2:\n"
            "    text: A receiver SHOULD validate the length.\n"
            "    section: '6.2'\n"
            "    level: SHOULD\n"
            "    layer: framing\n"
            "    testable: false\n"
            f"  {rfc}:8.1:\n"
            "    text: The address is checked.\n"
            "    section: '8.1'\n"
            "    level: MAY\n"
            "    layer: transport\n"
        )
        (home / "a_session.ivy").write_text(
            "#lang ivy1.7\n"
            "\n"
            "type sid\n"
            "\n"
            "action open(s:sid, t:sid)\n"
            "\n"
            "before open {\n"
            f"    require s ~= t; # [{rfc}:6.1:open]\n"
            f"    require s ~= t; # [{rfc}:6.1]\n"
            f"    require true; # [{rfc}:6.2]\n"
            "    # [" + rfc + ":6.1:close] the session closes on error\n"
            "    require s ~= t;\n"
            "}\n"
        )
        (home / "b_frame.ivy").write_text(
            "#lang ivy1.7\n"
            "\n"
            "type fid\n"
            "\n"
            "action recv(f:fid, g:fid)\n"
            "\n"
            "after recv {\n"
            f"    require f ~= g; # [{rfc}:6]\n"
            f"    require f ~= g; # [{rfc}:9.9:unknown]\n"
            "    require f ~= g; # [rfc7252:5.2]\n"
            f"    require f ~= g; # [{rfc}:6.1:open, {rfc}:8.1]\n"
            "}\n"
        )
    apt = root / "protocol-testing" / "apt"
    apt.mkdir(parents=True)
    (apt / "c_attack.ivy").write_text(
        "#lang ivy1.7\n"
        "\n"
        "type cid\n"
        "\n"
        "action probe(c:cid, d:cid)\n"
        "\n"
        "before probe {\n"
        "    require c ~= d; # [rfc9000:4.1:x]\n"
        "    require c ~= d; # [rfc9000:4.1]\n"
        "}\n"
    )
    return root


def _settled(value: Any, root: str) -> Any:
    """*value* with the moment's keys dropped and *root* spelled ``<root>``."""
    if isinstance(value, dict):
        return {
            key: _settled(item, root)
            for key, item in value.items()
            if key not in _MOMENT_KEYS
        }
    if isinstance(value, list):
        return [_settled(item, root) for item in value]
    if isinstance(value, str):
        return value.replace(root, "<root>")
    return value


async def read_replies(root: Path) -> dict[str, Any]:
    """Every call in ``CALLS`` on the workspace at *root*, settled, keyed by call."""
    app = get_mcp_app(workspace_root=str(root))
    replies: dict[str, Any] = {}
    for protocol, args in CALLS:
        result = await app.call_tool("ivy_coverage", {"protocol": protocol, **args})
        key = f"{protocol} {json.dumps(args, sort_keys=True)}"
        replies[key] = _settled(json.loads(extract_text(result)), str(root))
    return replies


@pytest.fixture(scope="module")
def pins() -> dict[str, Any]:
    return json.loads(PINS.read_text())


async def test_every_pinned_reply_is_read_again_unchanged(tmp_path, pins):
    replies = await read_replies(build_workspace(tmp_path))
    assert sorted(replies) == sorted(pins)
    for key, reply in replies.items():
        assert reply == pins[key], key
