"""Judged coverage is reported beside tag coverage, never instead of it."""

import json
import sys
from pathlib import Path

import pytest

IVY_ROOT = Path(__file__).resolve().parent.parent
if str(IVY_ROOT) not in sys.path:
    sys.path.insert(0, str(IVY_ROOT))

from ivy_lsp.core.semantic.readback import (
    ReadbackRecord,
    judged_req_ids,
    save_readbacks,
)
from ivy_lsp.mcp.tools.readback import report_readbacks
from ivy_lsp.mcp.tools.traceability import _stored_readback_req_ids, judged_counts
from tests.helpers.mcp_helpers import extract_text, get_mcp_app


@pytest.mark.unit
def test_a_witness_with_no_readback_is_unjudged():
    counts = judged_counts(covered_ids={"rfc4271:4.2"}, readback_req_ids=set())
    assert counts == {"judged": 0, "unjudged": 1}


@pytest.mark.unit
def test_a_witness_with_a_readback_is_judged():
    counts = judged_counts(
        covered_ids={"rfc4271:4.2"}, readback_req_ids={"rfc4271:4.2"}
    )
    assert counts == {"judged": 1, "unjudged": 0}


@pytest.mark.unit
def test_a_readback_for_an_uncovered_requirement_does_not_inflate_judged():
    counts = judged_counts(
        covered_ids={"rfc4271:4.2"}, readback_req_ids={"rfc4271:9.9"}
    )
    assert counts == {"judged": 0, "unjudged": 1}


# ---------------------------------------------------------------------------
# The lookup that feeds the wire
# ---------------------------------------------------------------------------


class _StubIndex:
    def __init__(self, index_dir):
        self.index_dir = index_dir


class _StubWorkspaceContext:
    def __init__(self, protocol_indexes):
        self.protocol_indexes = protocol_indexes


class _StubCtx:
    def __init__(self, protocol_indexes, root="/w"):
        self.workspace_context = _StubWorkspaceContext(protocol_indexes)
        self.root = root


def _record(witness, req_ids):
    return ReadbackRecord(
        witness_hash=witness,
        rendering="Asserts something literal.",
        model="claude-opus-5",
        created_at="2026-09-09T00:00:00+00:00",
        req_ids=req_ids,
    )


@pytest.mark.unit
def test_stored_readback_req_ids_unions_every_records_req_ids(tmp_path):
    save_readbacks(
        str(tmp_path),
        {
            "w1": _record("w1", ["rfc4271:4.2"]),
            "w2": _record("w2", ["rfc4271:4.3", "rfc4271:4.2"]),
        },
    )
    ctx = _StubCtx({"bgp": _StubIndex(str(tmp_path))}, root=str(tmp_path))

    assert _stored_readback_req_ids(ctx, "bgp") == {"rfc4271:4.2", "rfc4271:4.3"}


@pytest.mark.unit
def test_an_unresolvable_index_leaves_coverage_standing():
    """Judged coverage is additive, so a missing index must not raise or error.

    ``_resolve_index_dir`` answers an unindexed protocol with an
    ``error_response`` dict. Returning that from the coverage path would
    replace the tag-coverage numbers with an error -- the one thing this
    feature must never do -- so the lookup degrades to "no renderings",
    which is what an absent ``readbacks.json`` already means.
    """
    ctx = _StubCtx({"bgp": _StubIndex("/w/protocol-testing/bgp/.ivy-index")})

    assert _stored_readback_req_ids(ctx, "coap") == set()


# ---------------------------------------------------------------------------
# The two surfaces that count "judged" must not drift apart
# ---------------------------------------------------------------------------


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


@pytest.mark.unit
def test_report_and_judged_counts_agree_on_what_judged_means(tmp_path):
    """``ivy_readback(report)`` and ``ivy_coverage(stats)`` share one definition.

    They report over different denominators on purpose -- report over the
    manifests, ``judged_counts`` over the tag-covered ids -- but "this
    requirement carries a rendering" has to mean the same thing on both, or
    a reviewer reading the two numbers side by side is comparing nothing.
    Both now derive it from `judged_req_ids`; this pins that they still
    agree when the denominators are made equal.
    """
    protocol_dir = tmp_path / "protocol-testing" / "bgp"
    index_dir = protocol_dir / ".ivy-index"
    protocol_dir.mkdir(parents=True)
    (protocol_dir / "bgp_requirements.yaml").write_text(MANIFEST)
    records = {"w1": _record("w1", ["rfc4271:4.2.2"])}
    save_readbacks(str(index_dir), records)

    reported = report_readbacks(str(index_dir), str(tmp_path), "bgp")
    counted = judged_counts(
        covered_ids={"rfc4271:4.2.2", "rfc4271:4.3"},
        readback_req_ids=judged_req_ids(records),
    )

    assert reported["judged"] == counted["judged"] == 1
    assert reported["unjudged"] == counted["unjudged"] == 1


# ---------------------------------------------------------------------------
# The wire: ivy_coverage(mode="stats") carries the figure
# ---------------------------------------------------------------------------


@pytest.fixture
def tagged_workspace(tmp_path):
    """One manifest requirement, covered by one exact tag, with no read-back."""
    (tmp_path / "test_requirements.yaml").write_text(
        "rfc: RFC9000\n"
        "requirements:\n"
        "  rfc9000:8.1:\n"
        "    text: Receiver SHOULD validate address.\n"
        "    section: '8.1'\n"
        "    level: SHOULD\n"
        "    layer: transport\n"
        "    testable: true\n"
    )
    (tmp_path / "types.ivy").write_text("#lang ivy1.7\n\ntype cid\n")
    (tmp_path / "monitor.ivy").write_text(
        "#lang ivy1.7\n"
        "\n"
        "include types\n"
        "\n"
        "action send(src:cid, dst:cid)\n"
        "\n"
        "before send {\n"
        "    require src ~= dst; # [rfc9000:8.1]\n"
        "}\n"
    )
    return tmp_path


@pytest.mark.mcp
async def test_stats_reports_judged_beside_covered_without_disturbing_it(
    tagged_workspace,
):
    """The figure reaches the tool's own output, and ``covered`` is untouched.

    ``ivy_coverage`` does not call ``compute_coverage``; it credits inline.
    A ``judged_counts`` wired only into ``compute_coverage`` would leave this
    assertion failing, which is the whole point of asserting on the tool.
    """
    mcp = get_mcp_app(workspace_root=str(tagged_workspace))
    result = await mcp.call_tool("ivy_coverage", {"mode": "stats"})
    data = json.loads(extract_text(result))

    assert data["total"] == 1
    assert data["covered"] == 1
    assert data["coverage_percent"] == 100.0
    assert data["judged"] == 0
    assert data["unjudged"] == 1


@pytest.mark.mcp
async def test_a_recorded_rendering_moves_judged_and_nothing_else(
    tagged_workspace, monkeypatch
):
    """A read-back flips the requirement to judged, leaving tag coverage alone.

    The sibling test above pins the keys but reaches the lookup's empty
    path, so an implementation that hard-coded ``judged: 0`` would satisfy
    it. Substituting the lookup drives the other branch through the real
    tool: ``judged`` moves to 1 while ``covered`` and ``coverage_percent``
    do not move at all, which is the whole "beside, never instead of"
    contract stated as a test.
    """
    monkeypatch.setattr(
        "ivy_lsp.mcp.tools.traceability._stored_readback_req_ids",
        lambda ctx, protocol: {"rfc9000:8.1"},
    )
    mcp = get_mcp_app(workspace_root=str(tagged_workspace))
    result = await mcp.call_tool("ivy_coverage", {"mode": "stats"})
    data = json.loads(extract_text(result))

    assert data["judged"] == 1
    assert data["unjudged"] == 0
    assert data["covered"] == 1
    assert data["coverage_percent"] == 100.0
