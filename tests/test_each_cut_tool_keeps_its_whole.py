"""Each tool that cuts a list remembers it, so the reply's whole result holds every row.

Every reply here is rendered as a client receives it (raw JSON off), in a session whose
Session folder is under ``tmp_path`` (``session_folder`` of
``tests/helpers/kept_wholes.py``).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ivy_lsp.infra.config import reset_config
from ivy_lsp.lsp.viz_graphs import handle_action_dependency_graph
from ivy_lsp.mcp import tools
from ivy_lsp.mcp.tools import whole_result
from tests.helpers.graph_views import GraphServer, shared_state_graph
from tests.helpers.kept_wholes import closing_line, kept_files, session_folder
from tests.helpers.mcp_helpers import extract_text, get_mcp_app
from tests.helpers.reply import reply_text

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def session(monkeypatch, tmp_path):
    """Formatted replies, a Session folder under *tmp_path*, and no sidecar."""
    yield from session_folder(monkeypatch, tmp_path)


_SEND_IVY = (
    "#lang ivy1.7\n"
    "\n"
    "type cid\n"
    "\n"
    "action send(src:cid, dst:cid)\n"
    "\n"
    "before send {\n"
    "    require src ~= dst; # [rfc9000:99.1]\n"
    "}\n"
)


def _wide_coverage_app(root: Path, n: int):
    """A quic home whose manifest lists *n* requirements, none of them covered."""
    from tests.helpers.graph_views import rfc_gaps_graph

    quic = root / "protocol-testing" / "quic"
    quic.mkdir(parents=True)
    lines = ["rfc: RFC9000", "requirements:"]
    for i in range(1, n + 1):
        lines += [
            f"  rfc9000:{i}.1:",
            f"    text: Requirement {i}",
            f"    section: '{i}.1'",
            "    level: MUST",
        ]
    (quic / "quic_requirements.yaml").write_text("\n".join(lines) + "\n")
    (quic / "quic_send.ivy").write_text(_SEND_IVY)
    return get_mcp_app(requirement_graph=rfc_gaps_graph(), workspace_root=str(root))


def _text(result) -> str:
    """A reply's text: a rendered reply is a CallToolResult, a raw one is JSON text."""
    return reply_text(result) if hasattr(result, "content") else extract_text(result)


def _raw(monkeypatch) -> None:
    monkeypatch.setenv("IVY_LSP_RAW_JSON", "1")
    reset_config()


def _whole(path_line: str) -> dict:
    path = path_line.split("`")[1]
    return json.loads(Path(path).read_text())


# ---------------------------------------------------------------------------
# ivy_coverage
# ---------------------------------------------------------------------------


async def test_compact_stats_with_max_items_zero_lists_every_uncovered_id(
    monkeypatch, session
):
    _raw(monkeypatch)
    app = _wide_coverage_app(session, 60)
    data = json.loads(
        _text(
            await app.call_tool(
                "ivy_coverage", {"mode": "stats", "protocol": "quic", "max_items": 0}
            )
        )
    )
    assert len(data["uncovered_ids"]) == 60
    assert "uncovered_ids_truncated" not in data
    assert whole_result.UNCUT_KEY not in data


async def test_a_cut_stats_list_names_its_total(monkeypatch, session):
    _raw(monkeypatch)
    app = _wide_coverage_app(session, 60)
    data = json.loads(
        _text(
            await app.call_tool(
                "ivy_coverage", {"mode": "stats", "protocol": "quic", "max_items": 10}
            )
        )
    )
    assert len(data["uncovered_ids"]) == 10
    assert data["uncovered_ids_total"] == 60
    assert data["uncovered_ids_truncated"] is True


async def test_a_cut_stats_reply_names_its_total_and_the_preserved_whole(session):
    app = _wide_coverage_app(session, 60)
    text = _text(
        await app.call_tool(
            "ivy_coverage", {"mode": "stats", "protocol": "quic", "max_items": 10}
        )
    )
    assert "### Uncovered (60)" in text
    assert "- ... and 50 more" in text
    assert (
        closing_line(text) == "*The whole result is the preserved output named above.*"
    )


async def test_compact_false_shows_every_uncovered_id_under_its_heading(session):
    app = _wide_coverage_app(session, 60)
    text = _text(
        await app.call_tool(
            "ivy_coverage", {"mode": "stats", "protocol": "quic", "compact": False}
        )
    )
    assert "### Uncovered (all 60)" in text
    for i in (1, 31, 60):
        assert f"- `rfc9000:{i}.1`" in text
    assert "more" not in text.split("### Uncovered (all 60)")[1].split("###")[0]


async def test_a_cut_gaps_reply_with_no_protocol_keeps_its_whole_in_the_session_folder(
    session,
):
    app = _wide_coverage_app(session, 60)
    text = _text(
        await app.call_tool(
            "ivy_coverage",
            {"mode": "gaps", "relative_path": "protocol-testing/quic", "max_items": 5},
        )
    )
    (kept,) = kept_files(session)
    whole = json.loads(kept.read_text())
    assert len(whole["uncoveredRfcRequirements"]) > 5
    assert whole_result.UNCUT_KEY not in whole
    assert closing_line(text).startswith("*The whole result: `")
    total = len(whole["uncoveredRfcRequirements"])
    # The summary counts the list; the line under the table counts what it
    # leaves out.
    assert "### Uncovered RFC Requirements\n" in text
    assert f"*… and {total - 5} more rows*" in text


def test_gaps_renders_its_orphan_requirements_and_their_total(session):
    orphans = [
        {
            "id": f"req{i}",
            "kind": "require",
            "formulaText": "x",
            "file": "a.ivy",
            "line": i,
            "reason": "Action 'gone' not found in graph",
        }
        for i in range(3)
    ]
    data = {
        "success": True,
        "unguardedStateVars": [],
        "uncoveredRfcRequirements": [],
        "orphanRequirements": orphans,
        "orphan_requirements_total": 7,
        "orphan_requirements_truncated": True,
        "summary": {"orphanReqCount": 7},
    }
    whole_result.remember_uncut(data, "orphanRequirements", orphans * 2 + orphans[:1])
    text = tools._format_result("ivy_coverage", data)
    assert "**Orphan requirements**: 7" in text
    assert "### Orphan Requirements\n" in text
    assert "| `req0` | require | `a.ivy:0` | Action 'gone' not found in graph |" in text
    assert "*… and 4 more rows*" in text


# ---------------------------------------------------------------------------
# ivy_visualize
# ---------------------------------------------------------------------------


def test_a_graph_asked_to_keep_its_whole_hands_back_every_node_and_pair():
    server = GraphServer(shared_state_graph())
    params = {"includeStateVars": True, "maxItems": 2, "keepWhole": True}
    result = handle_action_dependency_graph(server, params)
    uncut = result[whole_result.UNCUT_KEY]
    assert len(result["nodes"]) == 2 and len(uncut["nodes"]) == 3
    assert len(uncut["edges"]) == 3
    # Copies: rewriting the view's nodes leaves the uncut ones alone.
    assert all(n is not m for n in result["nodes"] for m in uncut["nodes"])


def test_a_graph_not_asked_or_not_cut_hands_back_nothing_more():
    server = GraphServer(shared_state_graph())
    cut = handle_action_dependency_graph(
        server, {"includeStateVars": True, "maxItems": 2}
    )
    whole = handle_action_dependency_graph(
        server, {"includeStateVars": True, "maxItems": 0, "keepWhole": True}
    )
    assert whole_result.UNCUT_KEY not in cut
    assert whole_result.UNCUT_KEY not in whole


async def test_a_cut_graph_reply_keeps_every_node_with_its_line_shown_once(
    session, monkeypatch
):
    mcp = get_mcp_app(str(session), shared_state_graph())
    text = _text(
        await mcp.call_tool(
            "ivy_visualize",
            {"mode": "dependencies", "include_state_vars": True, "max_items": 2},
        )
    )
    whole = _whole(closing_line(text))
    assert len(whole["nodes"]) == 3 and len(whole["edges"]) == 3
    _raw(monkeypatch)
    view = json.loads(
        _text(
            await mcp.call_tool(
                "ivy_visualize",
                {"mode": "dependencies", "include_state_vars": True, "max_items": 2},
            )
        )
    )
    lines = {n["id"]: n["line"] for n in whole["nodes"]}
    for node in view["nodes"]:
        assert lines[node["id"]] == node["line"]


async def test_cut_layers_keep_every_layer(session, monkeypatch):
    from ivy_lsp.core.analysis.requirement_graph import ActionNode
    from tests.helpers.graph_views import two_action_graph

    graph = two_action_graph()
    graph.add_action(
        ActionNode(
            id="/close_conn",
            name="close_conn",
            qualified_name="other.close_conn",
            file="/test/other.ivy",
            line=3,
            protocol="",
        )
    )
    mcp = get_mcp_app(str(session), graph)
    text = _text(
        await mcp.call_tool("ivy_visualize", {"mode": "layers", "max_items": 1})
    )
    assert "**Layers**: 1 of 2" in text
    assert len(_whole(closing_line(text))["layers"]) == 2
    _raw(monkeypatch)
    data = json.loads(
        _text(await mcp.call_tool("ivy_visualize", {"mode": "layers", "max_items": 1}))
    )
    assert data["total_layers"] == 2 and data["truncated"] is True
    assert len(data["layers"]) == 1


# ---------------------------------------------------------------------------
# ivy_search, ivy_workflow_state standing
# ---------------------------------------------------------------------------


async def test_a_cut_search_keeps_every_match(session):
    from tests.helpers.search_tool import (
        SearchContext,
        registered_search,
        two_protocol_graph,
    )

    tool_fn = registered_search(SearchContext(two_protocol_graph()))
    reply = await tool_fn(q=".ivy", limit=1)
    text = reply.content[0].text
    whole = _whole(closing_line(text))
    assert len(whole["results"]) == 3
    assert whole["total_matches"] == 3


async def test_a_standing_report_cut_by_a_limit_keeps_every_line(session):
    from tests import record_fixtures as fx
    from tests.helpers.workflow_state_tool import (
        MockToolContext,
        registered_workflow_state,
    )

    for home in ("bgp", "quic"):
        (session / "protocol-testing" / home).mkdir(parents=True)
    fn = registered_workflow_state(MockToolContext(root=str(session)))
    for n in range(1, 6):
        fx.ticket(
            session,
            f"t-00000000000{n}",
            text=f"work {n}",
            opened_at=f"2026-10-0{n}T10:00:00+00:00",
        )
    reply = await fn(action="standing", protocol="bgp", limit=2)
    text = reply.content[0].text
    whole = _whole(closing_line(text))
    assert "work 5" in whole["report"]
    assert "lines left out" not in whole["report"]


# ---------------------------------------------------------------------------
# What the formatters say a cut left out
# ---------------------------------------------------------------------------


def test_an_iut_tail_names_the_whole_texts_length(session):
    data = {
        "verdict": "pass",
        "test_stdout": "x" * 5000,
        "test_stdout_total": 12000,
        "test_stderr": "short",
    }
    text = tools._format_result("ivy_iut_test", data)
    assert "### Test output (last 5000 of 12000 characters)" in text
    assert "### Test errors\n" in text


def test_a_present_layer_names_how_many_more_files_match(session):
    data = {
        "success": True,
        "mode": "check",
        "protocol": "bgp",
        "layers_present": [
            {"layer": "frame", "files": ["a.ivy", "b.ivy", "c.ivy"], "files_total": 7}
        ],
        "layers_missing": [],
        "suggestions": [],
    }
    text = tools._format_result("ivy_patterns", data)
    assert "- **frame**: `a.ivy`, `b.ivy`, `c.ivy`, ... and 4 more" in text


def test_a_gate_check_counts_every_unresolved_include(session):
    unresolved = [{"file": f"f{i}.ivy", "include": "gone"} for i in range(10)]
    data = {
        "protocol": "bgp",
        "gate_level": "minimal",
        "passed": False,
        "checks_passed": 0,
        "checks_total": 1,
        "checks": [
            {
                "check": "includes_resolve",
                "level": "minimal",
                "passed": False,
                "detail": "14 unresolved includes",
                "unresolved": unresolved,
                "unresolved_total": 14,
            }
        ],
    }
    text = tools._format_result("ivy_quality", {**data, "mode": "gate"})
    assert "  - ... and 9 more" in text
