"""Search is a case-insensitive substring match, as in the source design."""

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

IVY_ROOT = Path(__file__).resolve().parent.parent
if str(IVY_ROOT) not in sys.path:
    sys.path.insert(0, str(IVY_ROOT))

from ivy_lsp.core.analysis.requirement_graph import RequirementGraph, RequirementNode
from ivy_lsp.core.semantic.nodes import RfcRequirement
from ivy_lsp.mcp.context import ToolContext
from ivy_lsp.mcp.server import create_mcp_app
from ivy_lsp.mcp.tools.search import build_corpus, lexical_search, register_search_tools

RECORDS = [
    {
        "id": "a",
        "description": "Guards the hold timer lower bound.",
        "formula_text": "h >= 3",
    },
    {
        "id": "b",
        "description": "Checks the marker field is all ones.",
        "formula_text": "m = ones",
    },
]


@pytest.mark.unit
def test_match_is_case_insensitive():
    assert [r["id"] for r in lexical_search(RECORDS, "HOLD TIMER")] == ["a"]


@pytest.mark.unit
def test_formula_text_is_also_searched():
    assert [r["id"] for r in lexical_search(RECORDS, "ones")] == ["b"]


@pytest.mark.unit
def test_no_match_is_empty():
    assert lexical_search(RECORDS, "zzz") == []


@pytest.mark.unit
def test_an_empty_query_returns_nothing():
    assert lexical_search(RECORDS, "  ") == []


# ---------------------------------------------------------------------------
# Corpus construction: the join that gives each predicate a description
# ---------------------------------------------------------------------------

ROOT = "/w"
BGP_FILE = "/w/protocol-testing/bgp/bgp_stack/bgp_connection.ivy"
QUIC_FILE = "/w/protocol-testing/quic/quic_stack/quic_frame.ivy"


def _node(file, line, formula, tags, kind="require"):
    return RequirementNode(
        id=f"{file}:{line}",
        kind=kind,
        formula_text=formula,
        line=line,
        col=0,
        file=file,
        monitor_action="open_msg",
        mixin_kind="before",
        bracket_tags=list(tags),
        extraction_tier="ast",
    )


def _graph():
    """A two-protocol graph with one tagged and one untagged predicate."""
    graph = RequirementGraph()
    graph.add_rfc_requirement(
        RfcRequirement(
            id="rfc4271:4.2.2",
            rfc="RFC4271",
            section="4.2.2",
            text="Hold Time MUST be zero or at least three seconds.",
            level="MUST",
        )
    )
    graph.add_requirement(_node(BGP_FILE, 12, "h = 0 | h >= 3", ["rfc4271:4.2.2"]))
    graph.add_requirement(_node(BGP_FILE, 20, "marker = all_ones", []))
    graph.add_requirement(_node(QUIC_FILE, 5, "pkt.len > 0", []))
    graph.wire_coverage_edges()
    return graph


@pytest.mark.unit
def test_the_corpus_joins_each_predicate_to_its_rfc_description():
    """The description is the RFC sentence the predicate's tag points at.

    This is the field the source design makes mandatory. If the join broke,
    every record would still carry a formula and the four brief tests above
    would stay green, because they never build a corpus.
    """
    records = {r["id"]: r for r in build_corpus(_graph(), ROOT)}

    tagged = records["protocol-testing/bgp/bgp_stack/bgp_connection.ivy:13"]
    assert tagged["description"] == "Hold Time MUST be zero or at least three seconds."
    assert tagged["req_ids"] == ["rfc4271:4.2.2"]
    assert tagged["formula_text"] == "h = 0 | h >= 3"

    untagged = records["protocol-testing/bgp/bgp_stack/bgp_connection.ivy:21"]
    assert untagged["description"] == ""
    assert untagged["req_ids"] == []


@pytest.mark.unit
def test_a_record_shows_its_line_one_based_in_both_line_and_id():
    """The graph stores line 12 (0-based); a reader opens the file at line 13.

    The id is built by this tool and searched, so it carries the same 1-based
    line as ``line``; the graph node's own id is a key and is not touched.
    """
    graph = RequirementGraph()
    graph.add_requirement(_node(BGP_FILE, 12, "h = 0 | h >= 3", []))

    (record,) = build_corpus(graph, ROOT)

    assert record["line"] == 13
    assert record["id"] == "protocol-testing/bgp/bgp_stack/bgp_connection.ivy:13"
    assert f"{BGP_FILE}:12" in graph.requirements


@pytest.mark.unit
def test_the_bare_protocol_layout_is_scoped_too():
    """``<protocol>/...`` with no ``protocol-testing/`` prefix must resolve.

    ``infer_protocol_from_path`` falls back to ``parts[0] in
    _KNOWN_PROTOCOLS``, and ``parts[0]`` of an ABSOLUTE path is always "".
    So handing it ``node.file`` instead of the relative path silently
    supports only the ``protocol-testing/<p>/`` layout, and every record in
    a bare-layout workspace gets ``protocol: ""`` -- unscopeable, with no
    error to say so.
    """
    graph = RequirementGraph()
    graph.add_requirement(_node("/w/bgp/bgp_stack/bgp_connection.ivy", 7, "h >= 3", []))

    records = build_corpus(graph, ROOT)

    assert [r["protocol"] for r in records] == ["bgp"]


@pytest.mark.unit
def test_record_ids_are_workspace_relative():
    """An absolute path would make the workspace root itself a match.

    ``id`` is one of the searched fields, so a record keyed by
    ``/Users/<name>/.../protocol-testing/bgp/...`` would answer a query for
    the user's own name, or for "Documents", with every record in the
    corpus.
    """
    records = build_corpus(_graph(), ROOT)

    assert all(not r["id"].startswith("/") for r in records)
    assert lexical_search(records, "/w") == []
    assert len(lexical_search(records, "bgp_connection")) == 2


# ---------------------------------------------------------------------------
# The tool: scoping, and "found nothing" vs "could not look"
# ---------------------------------------------------------------------------


class _StubCtx:
    """Minimal ToolContext stand-in exposing only what ivy_search reads."""

    def __init__(self, graph, root=ROOT, status=None):
        self._graph = graph
        self.root = root
        self._status = status if status is not None else {"state": "ready"}

    async def get_req_graph_or_none(self, timeout: float = 0.0):
        return self._graph

    def get_req_graph_status(self):
        return dict(self._status)

    def get_deep_index_window(self):
        # The stdio MCP process's answer: it runs no deep index.
        return None

    def build_context_metadata(self):
        return {}


def _register_and_capture(ctx):
    """Register the search tool on a mock MCP and return the tool function."""
    mcp = MagicMock()
    tool_fn = None

    def capture_tool():
        def decorator(fn):
            nonlocal tool_fn
            tool_fn = fn
            return fn

        return decorator

    mcp.tool = capture_tool
    register_search_tools(mcp, ctx)
    assert tool_fn is not None, "ivy_search tool was not registered"
    return tool_fn


@pytest.mark.mcp
async def test_an_unreadable_corpus_is_an_error_not_an_empty_result():
    """The graph's build failed for good, so there is no graph to read.

    Answering that with ``results: []`` would be byte-identical to a genuine
    no-match, which is the confusion ``_extraction_tiers`` returns ``None``
    rather than ``[]`` to avoid.

    The reason is asserted, not just the message. Left unstamped, the floor
    types an unstamped falsy payload ERROR/``internal_error`` -- a crash-shaped
    reason for a graph that is merely unbuilt, and one that reaches hooks via
    ``structuredContent`` where the prose never does. ``_typed`` writes
    ``outcome`` into the raw handler dict, so this is visible even under the
    suite's autouse ``IVY_LSP_RAW_JSON=1``.
    """
    failed = {"state": "failed", "error": "Permanent: no ivy", "permanent": True}
    tool_fn = _register_and_capture(_StubCtx(None, status=failed))

    result = await tool_fn(q="hold timer")

    assert result["success"] is False
    assert "results" not in result
    assert "corpus" in result["message"]
    assert result["outcome"]["reason"] == "model_not_ready"
    assert result["outcome"]["status"] == "ERROR"


@pytest.mark.mcp
async def test_a_scoped_search_reports_the_corpus_it_actually_searched():
    """corpus_size separates "no match" from "scoped down to nothing"."""
    tool_fn = _register_and_capture(_StubCtx(_graph()))

    real_miss = await tool_fn(q="zzz", protocol="bgp")
    assert real_miss["count"] == 0
    assert real_miss["corpus_size"] == 2
    assert "note" not in real_miss

    empty_scope = await tool_fn(q="zzz", protocol="coap")
    assert empty_scope["count"] == 0
    assert empty_scope["corpus_size"] == 0
    assert "coap" in empty_scope["note"]

    # quic's only predicate is untagged, so described_records is 0 while the
    # manifests demonstrably loaded. Asserting "note" not in for bgp alone --
    # which has a tagged record -- is what let a false cause ship here.
    untagged_scope = await tool_fn(q="zzz", protocol="quic")
    assert untagged_scope["corpus_size"] == 1
    assert untagged_scope["described_records"] == 0
    assert "note" in untagged_scope


@pytest.mark.mcp
async def test_an_untagged_scope_is_not_blamed_on_missing_manifests():
    """described_records 0 proxies two states; only one is a broken workspace.

    This plugin's triage routes "no RFC annotations" to a wedged-server
    restart, so telling a user with a healthy server and one untagged
    protocol that the manifests failed sends them to restart infrastructure
    for nothing.
    """
    loaded = _register_and_capture(_StubCtx(_graph()))
    absent = _register_and_capture(_StubCtx(_graph_without_manifests()))

    untagged = await loaded(q="zzz", protocol="quic")
    no_manifests = await absent(q="zzz")

    assert untagged["described_records"] == 0
    assert no_manifests["described_records"] == 0

    # Same counter, opposite causes, and the notes must not be confusable.
    assert "not a broken workspace" in untagged["note"]
    assert "appear not to have loaded" not in untagged["note"]

    assert "appear not to have loaded" in no_manifests["note"]
    assert "not a broken workspace" not in no_manifests["note"]


def _graph_without_manifests():
    """Tagged predicates, but no RFC requirements ever loaded.

    ``model_builder.py:561-575`` loads manifests in a separate best-effort
    step and wires COVERS only ``if graph.rfc_requirements``. So this is a
    real, anticipated state -- not a contrived one.
    """
    graph = RequirementGraph()
    graph.add_requirement(_node(BGP_FILE, 12, "h = 0 | h >= 3", ["rfc4271:4.2.2"]))
    graph.add_requirement(_node(BGP_FILE, 20, "marker = all_ones", []))
    graph.wire_coverage_edges()
    return graph


@pytest.mark.mcp
async def test_a_corpus_with_no_descriptions_says_so_instead_of_reporting_a_miss():
    """A missing manifest empties the load-bearing field and moves nothing else.

    Every record still matches on formula and id, so corpus_size,
    total_matches, count and truncated are all identical to a genuine miss.
    Without described_records the two are indistinguishable, and the tool
    would be telling the caller "real miss" for a search whose description
    half was matching against empty strings.
    """
    tool_fn = _register_and_capture(_StubCtx(_graph_without_manifests()))

    blind = await tool_fn(q="Hold Time MUST be zero")

    assert blind["corpus_size"] == 2
    assert blind["described_records"] == 0
    assert blind["count"] == 0
    assert "manifests appear not to have loaded" in blind["note"]

    # The same query against a corpus whose manifests DID load finds it, and
    # reports no such note -- otherwise the assertions above would pass on a
    # tool that emitted the warning unconditionally.
    sighted = await _register_and_capture(_StubCtx(_graph()))(
        q="Hold Time MUST be zero"
    )
    assert sighted["described_records"] == 1
    assert sighted["count"] == 1
    assert "note" not in sighted


@pytest.mark.mcp
async def test_results_come_back_in_corpus_order():
    """The defining constraint: no ranking. Nothing else in the suite pins it.

    A drift to ``sorted(matches, key=score)`` in the handler leaves every
    other test green, because they assert on counts and set membership.
    """
    tool_fn = _register_and_capture(_StubCtx(_graph()))

    result = await tool_fn(q=".ivy")

    assert [r["id"] for r in result["results"]] == [
        "protocol-testing/bgp/bgp_stack/bgp_connection.ivy:13",
        "protocol-testing/bgp/bgp_stack/bgp_connection.ivy:21",
        "protocol-testing/quic/quic_stack/quic_frame.ivy:6",
    ]


@pytest.mark.mcp
async def test_the_protocol_scope_is_case_insensitive():
    tool_fn = _register_and_capture(_StubCtx(_graph()))

    assert (await tool_fn(q=".ivy", protocol="BGP"))["corpus_size"] == 2


@pytest.mark.mcp
async def test_an_unscoped_search_covers_every_indexed_protocol():
    tool_fn = _register_and_capture(_StubCtx(_graph()))

    result = await tool_fn(q=".ivy")

    assert result["corpus_size"] == 3
    assert {r["protocol"] for r in result["results"]} == {"bgp", "quic"}


@pytest.mark.mcp
async def test_a_blank_query_is_refused_rather_than_answered_with_zero():
    """A blank query searched nothing; reporting 0 hits would imply it did."""
    tool_fn = _register_and_capture(_StubCtx(_graph()))

    result = await tool_fn(q="   ")

    assert result["success"] is False
    assert "results" not in result


@pytest.mark.mcp
async def test_truncation_is_visible_in_the_result():
    """A capped result must not read as the complete set of matches."""
    tool_fn = _register_and_capture(_StubCtx(_graph()))

    result = await tool_fn(q=".ivy", limit=1)

    assert len(result["results"]) == 1
    assert result["count"] == 1
    assert result["total_matches"] == 3
    assert result["truncated"] is True


@pytest.mark.mcp
async def test_a_non_positive_limit_is_refused():
    """limit=0 would return nothing while reporting a healthy corpus."""
    tool_fn = _register_and_capture(_StubCtx(_graph()))

    result = await tool_fn(q="hold", limit=0)

    assert result["success"] is False
    assert "limit" in result["message"]


@pytest.mark.mcp
async def test_a_query_is_matched_literally_with_no_fuzzy_fallback():
    """Substring, not similarity. A near-miss must stay a miss.

    "holdtimer" is one edit from a real description and shares every word
    stem with it; any fuzzy, token-split, or stemmed matcher would return
    the hold-timer record here.
    """
    tool_fn = _register_and_capture(_StubCtx(_graph()))

    assert (await tool_fn(q="holdtimer"))["count"] == 0
    assert (await tool_fn(q="timer hold"))["count"] == 0
    assert (await tool_fn(q="hold time"))["count"] == 1


# ---------------------------------------------------------------------------
# The description: which records carry Ivy's printed form
# ---------------------------------------------------------------------------


async def _registered_description() -> str:
    """Return ivy_search's registered description, one space per whitespace run.

    The text is read as the MCP app registers it (dedented); its line breaks
    are the docstring's wrapping, not part of what it says.
    """
    app = create_mcp_app(ToolContext(root="/tmp/test-ivy-search-description"))
    tools = {t.name: t for t in await app.list_tools()}
    return " ".join(tools["ivy_search"].description.split())


@pytest.mark.mcp
async def test_the_description_says_a_record_ivys_parser_read_holds_its_printed_form():
    """A record Ivy's parser read holds Ivy's printed formula, not the source.

    The printer quotes names and numerals and writes a comparison as a
    prefix call, so a query written as Ivy source can miss such a record,
    and a result cannot be pasted back as Ivy. The description shows one
    printed formula and says it is not Ivy source.
    """
    description = await _registered_description()

    assert "`src = x` reads `=('fml:src', 'x')`" in description
    assert "The printed form is not Ivy source" in description


@pytest.mark.mcp
async def test_the_description_asks_for_a_word_or_name_rather_than_a_phrase():
    """A name matches both forms of formula text; a phrase of Ivy may not."""
    description = await _registered_description()

    assert "Search for a word or name that would literally appear." in description
    assert "Search for a phrase that would literally appear." not in description
