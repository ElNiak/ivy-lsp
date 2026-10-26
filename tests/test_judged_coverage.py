"""Judged coverage is reported beside tag coverage, never instead of it."""

import json
from types import SimpleNamespace

import pytest

from ivy_lsp.core.semantic.readback import (
    ReadbackRecord,
    judged_req_ids,
    load_readbacks,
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

    req_ids, warning = _stored_readback_req_ids(ctx, "bgp")

    assert req_ids == {"rfc4271:4.2", "rfc4271:4.3"}
    assert warning is None


@pytest.mark.unit
def test_a_lookup_that_ran_and_found_nothing_does_not_warn(tmp_path):
    """An empty index is an honest zero, and must not be flagged as a failure.

    The warning distinguishes "could not look" from "looked and found none";
    it is worthless if it also fires on the latter.
    """
    ctx = _StubCtx({"bgp": _StubIndex(str(tmp_path))}, root=str(tmp_path))

    assert _stored_readback_req_ids(ctx, "bgp") == (set(), None)


@pytest.mark.unit
def test_an_unresolvable_index_leaves_coverage_standing_and_says_so():
    """Judged coverage is additive, so a missing index must not raise or error.

    ``_resolve_index_dir`` answers an unindexed protocol with an
    ``error_response`` dict. Returning that from the coverage path would
    replace the tag-coverage numbers with an error -- the one thing this
    feature must never do -- so the lookup degrades to the empty set.

    But an empty set alone is byte-identical to "nothing is judged", and here
    it means "nothing was consulted". Coverage for such a protocol is still
    real, because it comes from the manifests on disk rather than from the
    index, so a bare ``judged: 0`` beside a real ``covered`` would be
    fabricated. The reason travels back for the caller to surface.
    """
    ctx = _StubCtx({"bgp": _StubIndex("/w/protocol-testing/bgp/.ivy-index")})

    req_ids, warning = _stored_readback_req_ids(ctx, "coap")

    assert req_ids == set()
    assert warning is not None
    assert "run ivy_index first" in warning


def _judged_warning(cause):
    return (
        f"Judged coverage was not computed: {cause} Tag coverage above is "
        "unaffected; 'judged' reads 0 because no read-back index was consulted, "
        "not because nothing is judged."
    )


@pytest.mark.unit
def test_a_sidecar_context_says_its_tools_do_not_read_the_stored_indexes():
    """A sidecar's tool context holds no stored-index context and is never rebound.

    The warning names that cause after its usual prefix, and advises nothing:
    ``ivy_index`` reloads only a context that exists.
    """
    ctx = SimpleNamespace(
        workspace_context=None,
        workspace_context_error=None,
        _lsp_server_ref=object(),
        get_stored_index_load=lambda: {"state": "not_started"},
    )

    req_ids, warning = _stored_readback_req_ids(ctx, "bgp")

    assert req_ids == set()
    assert warning == _judged_warning(
        "This Language Server's tools do not read its stored indexes, so no "
        "read-back index can be consulted on this route."
    )
    assert "ivy_index" not in warning


@pytest.mark.unit
def test_a_failed_load_says_so_with_its_error_and_the_restart():
    ctx = SimpleNamespace(
        workspace_context=None,
        workspace_context_error="RuntimeError: boom",
        get_stored_index_load=lambda: {
            "state": "failed",
            "error": "RuntimeError: boom",
        },
    )

    _, warning = _stored_readback_req_ids(ctx, "bgp")

    assert warning == _judged_warning(
        "This server's stored-index load failed (RuntimeError: boom), so no "
        "read-back index can be consulted. Restart the MCP server to load the "
        "stored indexes again."
    )
    assert "ivy_index" not in warning


@pytest.mark.unit
def test_a_null_req_ids_on_disk_does_not_take_coverage_down_with_it(tmp_path):
    """``"req_ids": null`` must not reach the consumers that iterate it.

    A ``default_factory`` does not fire for a key that is present and null,
    and `load_readbacks` reconstructs with ``ReadbackRecord(**value)``,
    catching only a construction-time ``TypeError`` -- so a null passes the
    forgiving filter intact and then raises ``'NoneType' object is not
    iterable`` in `judged_req_ids`.

    That is not a cosmetic failure. ``ivy_coverage`` runs under
    ``@safe_tool``, so the exception would come back as an error response and
    the caller would lose ``covered`` and ``coverage_percent`` entirely --
    exactly the outcome "beside, never instead of" exists to prevent -- and
    the ``gaps`` and ``diff`` modes share the handler, so all three would go
    down together.
    """
    (tmp_path / "readbacks.json").write_text(
        json.dumps(
            {
                "w1": {
                    "witness_hash": "w1",
                    "rendering": "Asserts something literal.",
                    "model": "claude-opus-5",
                    "created_at": "2026-09-09T00:00:00+00:00",
                    "req_ids": None,
                },
                "w2": {
                    "witness_hash": "w2",
                    "rendering": "Asserts something else.",
                    "model": "claude-opus-5",
                    "created_at": "2026-09-09T00:00:00+00:00",
                    "req_ids": ["rfc4271:4.3"],
                },
            }
        )
    )

    records = load_readbacks(str(tmp_path))

    assert records["w1"].req_ids == []
    # The well-formed sibling still counts: normalising the bad entry must
    # not cost the good one, which is the whole reason load_readbacks skips
    # rather than aborts.
    assert judged_req_ids(records) == {"rfc4271:4.3"}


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
    """Two manifest requirements, exactly one of them covered by an exact tag.

    The second requirement is uncovered on purpose. With only the covered one
    present, ``covered_ids`` and the full manifest id set are the same set, so
    wiring the call site to the manifest ids instead -- the over-crediting
    this whole feature exists to prevent -- would leave both tool-level tests
    green. The uncovered requirement is what makes that substitution fail.
    """
    (tmp_path / "test_requirements.yaml").write_text(
        "rfc: RFC9000\n"
        "requirements:\n"
        "  rfc9000:8.1:\n"
        "    text: Receiver SHOULD validate address.\n"
        "    section: '8.1'\n"
        "    level: SHOULD\n"
        "    layer: transport\n"
        "    testable: true\n"
        "  rfc9000:8.2:\n"
        "    text: Receiver MUST discard an invalid token.\n"
        "    section: '8.2'\n"
        "    level: MUST\n"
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

    assert data["total"] == 2
    assert data["covered"] == 1
    assert data["coverage_percent"] == 50.0
    # Over the *covered* id, not over both manifest ids: an uncovered
    # requirement is not waiting for a rendering, it is waiting for a witness.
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
        lambda ctx, protocol: ({"rfc9000:8.1"}, None),
    )
    mcp = get_mcp_app(workspace_root=str(tagged_workspace))
    result = await mcp.call_tool("ivy_coverage", {"mode": "stats"})
    data = json.loads(extract_text(result))

    assert data["judged"] == 1
    assert data["unjudged"] == 0
    assert data["covered"] == 1
    assert data["coverage_percent"] == 50.0


@pytest.mark.mcp
async def test_a_judged_zero_the_lookup_never_produced_is_flagged(tagged_workspace):
    """The tool says when ``judged: 0`` means "could not look".

    This workspace has no loaded protocol index, so the lookup really does
    degrade -- no substitution needed. The figure still ships (a caller must
    not have to tell a missing key from a zero), and ``covered`` is still
    real, which is precisely why the zero beside it needs saying out loud.
    """
    mcp = get_mcp_app(workspace_root=str(tagged_workspace))
    result = await mcp.call_tool("ivy_coverage", {"mode": "stats"})
    data = json.loads(extract_text(result))

    assert data["judged"] == 0
    assert data["covered"] == 1
    assert any(
        "Judged coverage was not computed" in w for w in data.get("warnings", [])
    )
