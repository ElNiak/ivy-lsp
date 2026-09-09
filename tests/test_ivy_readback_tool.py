"""ivy_readback prepares blind input, records renderings, and reports pairs."""

import sys
from pathlib import Path

import pytest

IVY_ROOT = Path(__file__).resolve().parent.parent
if str(IVY_ROOT) not in sys.path:
    sys.path.insert(0, str(IVY_ROOT))

from ivy_lsp.core.semantic.readback import load_readbacks, witness_hash
from ivy_lsp.mcp.tools.readback import (
    _resolve_index_dir,
    prepare_readback,
    record_readback,
    report_readbacks,
)

SOURCE = """#lang ivy1.7
action open_msg(h: hold_time) = {
    # [rfc4271:4.2.2] Hold Time MUST be zero or at least three seconds
    require h = 0 | h >= 3;
}
"""

MANIFEST = """rfc: RFC4271
requirements:
  rfc4271:4.2.2:
    text: "Hold Time MUST be zero or at least three seconds."
    section: "4.2.2"
    level: MUST
  rfc4271:4.3:
    text: "An UPDATE message MUST carry a well-formed path attribute."
    section: "4.3"
    level: MUST
"""


@pytest.mark.mcp
def test_prepare_returns_blind_input_without_the_tag(tmp_path):
    path = tmp_path / "bgp.ivy"
    path.write_text(SOURCE)
    out = prepare_readback(
        str(path), line=3, formula_text="h = 0 | h >= 3", kind="require"
    )
    assert "rfc4271" not in out["blind_input"]
    assert out["witness_hash"] == witness_hash("h = 0 | h >= 3", "require")


@pytest.mark.mcp
def test_record_persists_the_rendering(tmp_path):
    key = witness_hash("h = 0 | h >= 3", "require")
    record_readback(
        str(tmp_path),
        witness_hash=key,
        rendering="Asserts h is zero or at least three.",
        model="claude-opus-5",
        req_ids=["rfc4271:4.2.2"],
    )
    stored = load_readbacks(str(tmp_path))
    assert stored[key].rendering.startswith("Asserts h is zero")
    assert stored[key].req_ids == ["rfc4271:4.2.2"]


@pytest.mark.mcp
def test_report_pairs_each_rendering_with_its_requirement_text(tmp_path):
    """The comparison surface: RFC sentence beside the auditor's rendering.

    The brief's two tests never execute this path, and it is where the
    brief was most wrong -- ``load_requirements_from_manifests`` returns a
    list of ``RfcRequirement``, not a mapping.
    """
    protocol_dir = tmp_path / "protocol-testing" / "bgp"
    index_dir = protocol_dir / ".ivy-index"
    protocol_dir.mkdir(parents=True)
    (protocol_dir / "bgp_requirements.yaml").write_text(MANIFEST)

    key = witness_hash("h = 0 | h >= 3", "require")
    record_readback(
        str(index_dir),
        witness_hash=key,
        rendering="Asserts h is zero or at least three.",
        model="claude-opus-5",
        req_ids=["rfc4271:4.2.2"],
    )

    out = report_readbacks(str(index_dir), str(tmp_path), "bgp")

    assert out["judged"] == 1
    assert out["unjudged"] == 1
    assert len(out["pairs"]) == 1
    pair = out["pairs"][0]
    assert pair["req_id"] == "rfc4271:4.2.2"
    assert pair["rfc_text"].startswith("Hold Time MUST be zero")
    assert pair["rendering"].startswith("Asserts h is zero")
    assert pair["model"] == "claude-opus-5"


@pytest.mark.mcp
def test_report_ignores_a_rendering_tagged_with_an_unknown_requirement(tmp_path):
    """A req_id with no manifest entry pairs with nothing rather than crashing."""
    protocol_dir = tmp_path / "protocol-testing" / "bgp"
    index_dir = protocol_dir / ".ivy-index"
    protocol_dir.mkdir(parents=True)
    (protocol_dir / "bgp_requirements.yaml").write_text(MANIFEST)

    record_readback(
        str(index_dir),
        witness_hash=witness_hash("x > 0", "require"),
        rendering="Asserts x is positive.",
        model="claude-opus-5",
        req_ids=["rfc4271:9.9.9"],
    )

    out = report_readbacks(str(index_dir), str(tmp_path), "bgp")

    assert out["pairs"] == []
    assert out["judged"] == 0
    assert out["unjudged"] == 2


class _StubIndex:
    def __init__(self, index_dir):
        self.index_dir = index_dir


class _StubWorkspaceContext:
    def __init__(self, protocol_indexes):
        self.protocol_indexes = protocol_indexes


class _StubCtx:
    def __init__(self, protocol_indexes):
        self.workspace_context = _StubWorkspaceContext(protocol_indexes)


@pytest.mark.mcp
def test_index_dir_comes_from_the_loaded_protocol_index():
    """The resolver reads ProtocolIndex.index_dir; it never rebuilds the path.

    The brief invented ``ctx.index_dir_for()``. Reconstructing
    ``protocol-testing/<p>/.ivy-index`` here instead would be a second copy
    of a layout ``WorkspaceContext.load_indexes`` already owns.
    """
    ctx = _StubCtx({"bgp": _StubIndex("/w/protocol-testing/bgp/.ivy-index")})

    assert _resolve_index_dir(ctx, "bgp") == (
        "/w/protocol-testing/bgp/.ivy-index",
        "bgp",
    )


@pytest.mark.mcp
def test_index_dir_is_inferred_when_exactly_one_protocol_is_indexed():
    ctx = _StubCtx({"quic": _StubIndex("/w/protocol-testing/quic/.ivy-index")})

    assert _resolve_index_dir(ctx, None) == (
        "/w/protocol-testing/quic/.ivy-index",
        "quic",
    )


@pytest.mark.mcp
def test_unindexed_protocol_is_an_error_rather_than_a_guessed_path():
    ctx = _StubCtx({"bgp": _StubIndex("/w/protocol-testing/bgp/.ivy-index")})

    result = _resolve_index_dir(ctx, "coap")

    assert result["success"] is False
    assert "run ivy_index first" in result["message"]


@pytest.mark.mcp
def test_ambiguous_protocol_is_an_error():
    ctx = _StubCtx(
        {
            "bgp": _StubIndex("/w/protocol-testing/bgp/.ivy-index"),
            "quic": _StubIndex("/w/protocol-testing/quic/.ivy-index"),
        }
    )

    result = _resolve_index_dir(ctx, None)

    assert result["success"] is False
    assert "pass protocol=" in result["message"]
