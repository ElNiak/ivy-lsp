"""An ivy-tools reply states each fact once and renders its rows as tables.

One shaping step (:mod:`ivy_lsp.mcp.tools.facts_once`) removes from a result what
another of its fields already states, after the outcome is derived and before the
result is formatted, kept or handed over the delegated hop. Row-shaped lists
render as tables, and a collapsed row carries its Count and its first three
sites, the rest named by the reply's closing line.

Every reply here is rendered as a client receives it: raw JSON off.
"""

from __future__ import annotations

import asyncio
import copy
import json
from unittest.mock import AsyncMock, patch

import pytest

from ivy_lsp.core.ivy_run import IvyRunner, ServerInterpreter
from ivy_lsp.infra.config import reset_config
from ivy_lsp.mcp import outcome as oc
from ivy_lsp.mcp import tools
from ivy_lsp.mcp.tools import whole_result
from ivy_lsp.mcp.tools.formatters import primitives
from tests.helpers.bgp_workspace import BGP_TEST, bgp_workspace
from tests.helpers.kept_wholes import kept_files, session_folder
from tests.helpers.mcp_helpers import get_mcp_app
from tests.helpers.reply import reply_text
from tests.helpers.rfc_section_call import body_of as _body
from tests.helpers.run_result import run_result
from tests.helpers.verify_runs import checks_by_isolate
from tests.helpers.verify_tool import registered_verify_listing

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def session(monkeypatch, tmp_path):
    """Formatted replies, a Session folder under *tmp_path*, and no sidecar."""
    yield from session_folder(monkeypatch, tmp_path)


def _render(tool: str, result: dict) -> str:
    text = tools._format_result(tool, result)
    assert isinstance(text, str), text
    return text


def _whole(tmp_path) -> dict:
    files = kept_files(tmp_path)
    assert len(files) == 1, files
    return json.loads(files[0].read_text())


# ---------------------------------------------------------------------------
# compile and verify: a summary prints only when new; no header fact in the body
# ---------------------------------------------------------------------------


_COMPILE_PATCH = "ivy_lsp.core.ivy_run.IvyRunner.compile"
_COMPILE_IMPORTABLE = "ivy_lsp.core.ivy_run.ServerInterpreter.importable"


def _compile_reply(tmp_path, result: dict) -> str:
    """The real ``ivy_compile`` handler's reply on a compile that returns *result*."""
    bgp_workspace(tmp_path)
    mcp = get_mcp_app(workspace_root=str(tmp_path))

    async def call():
        with (
            patch(_COMPILE_PATCH, AsyncMock(return_value=run_result(**result))),
            patch(_COMPILE_IMPORTABLE, return_value=True),
        ):
            return await mcp.call_tool(
                "ivy_compile", {"relative_path": BGP_TEST, "protocol": "bgp"}
            )

    return reply_text(asyncio.run(call()))


def _detail(text: str) -> str:
    """The outcome's detail, as the reply header states it."""
    header = oc.parse_reply_header(text)
    assert header is not None, text
    return header["outcome"]["detail"] or ""


def _compile_failure() -> dict:
    return {
        "success": False,
        "target": "test",
        "duration_seconds": 1.5,
        "diagnostics": [
            {
                "severity": "error",
                "file": "bgp_open.ivy",
                "line": 3,
                "message": "unresolved symbol hold_time",
            }
        ],
        "error_summary": "bgp_open.ivy:3: unresolved symbol hold_time",
        "raw_output": "bgp_open.ivy: line 3: error: unresolved symbol hold_time",
    }


def test_a_compile_failure_states_its_summary_once(tmp_path):
    text = _compile_reply(tmp_path, _compile_failure())
    assert "### Error Summary" not in text
    # The header's Detail says it; the diagnostics table locates it.
    assert text.count("bgp_open.ivy:3: unresolved symbol hold_time") == 1


def test_the_result_leaves_a_summary_the_detail_states():
    from ivy_lsp.mcp.tools import facts_once

    result = _compile_failure()
    outcome = {"detail": result["error_summary"]}
    facts_once.shape("ivy_compile", result, outcome=outcome)
    assert "error_summary" not in result


def test_a_summary_the_detail_contains_is_said_once(tmp_path):
    # A timed-out compile's detail quotes its summary, a raw line no
    # diagnostic states.
    result = {
        "success": False,
        "timed_out": True,
        "exit_message": "killed by signal 9",
        "error_summary": "z3 gave up on the isolate",
        "diagnostics": [],
        "duration_seconds": 300.0,
    }
    text = _compile_reply(tmp_path, result)
    assert "z3 gave up on the isolate" in _detail(text)
    assert "### Error Summary" not in text
    assert text.count("z3 gave up on the isolate") == 1


def test_duration_target_and_isolate_are_stated_by_the_header_alone(tmp_path):
    text = _compile_reply(tmp_path, _compile_failure())
    assert text.count("**Duration**") == 1
    assert text.count("**Target**") == 1
    verify = {
        "success": True,
        "isolate": "this",
        "duration_seconds": 2.0,
        "check_results": {
            "total": 5,
            "passed": 5,
            "failed": 0,
            "isolate_summary": [{"name": "this", "total": 5, "passed": 5, "failed": 0}],
            "failed_checks": [],
        },
        "diagnostics": [],
    }
    verify["outcome"] = oc.compute_verify_outcome(verify, "this")
    text = _render("ivy_verify", verify)
    assert text.count("**Duration**") == 1
    assert text.count("**Isolate**") == 1


def test_a_summary_no_other_field_states_still_prints():
    result = {
        "success": True,
        "duration_seconds": 2.0,
        "check_results": {
            "total": 5,
            "passed": 5,
            "failed": 0,
            "isolate_summary": [{"name": "this", "total": 5, "passed": 5, "failed": 0}],
            "failed_checks": [],
        },
        "diagnostics": [],
        "error_summary": "5/5 checks passed",
    }
    result["outcome"] = oc.compute_verify_outcome(result, "this")
    text = _render("ivy_verify", result)
    assert "### Error Summary\n5/5 checks passed" in text


@pytest.mark.parametrize(
    "result",
    [
        {"staging_failed": "the folder is read-only"},
        {"timed_out": True, "exit_message": "killed", "error_summary": ""},
        {
            "success": False,
            "diagnostics": [
                {
                    "severity": "error",
                    "file": "a.cpp",
                    "message": "fatal error: x.h: No such file",
                }
            ],
        },
        {"success": False, "diagnostics": [{"severity": "error", "message": "m"}]},
        {"success": False, "diagnostics": []},
    ],
)
def test_every_failing_compile_outcome_carries_a_detail(tmp_path, result):
    header = oc.parse_reply_header(_compile_reply(tmp_path, result))
    assert header is not None
    assert header["outcome"]["status"] != oc.PASS
    assert header["outcome"]["detail"]


@pytest.mark.parametrize(
    "result",
    [
        {"success": False, "diagnostics": [{"severity": "error", "message": "m"}]},
        {"success": False, "timed_out": True, "diagnostics": []},
        {"success": False, "diagnostics": []},
    ],
)
def test_every_failing_verify_outcome_carries_a_detail(result):
    out = oc.compute_verify_outcome(result, "this")
    assert out["status"] != oc.PASS
    assert out["detail"]


def test_failed_checks_render_as_a_table():
    result = {
        "success": False,
        "duration_seconds": 1.0,
        "check_results": {
            "total": 5,
            "passed": 4,
            "failed": 1,
            "isolate_summary": [{"name": "iso", "total": 5, "passed": 4, "failed": 1}],
            "failed_checks": [
                {
                    "isolate": "iso",
                    "action_context": "ext:recv",
                    "checks": [{"file": "f.ivy", "line": 3, "type": "assertion"}],
                }
            ],
        },
        "diagnostics": [],
    }
    result["outcome"] = oc.compute_verify_outcome(result, "iso")
    body = _body(_render("ivy_verify", result))
    assert "| Isolate | Context | Location | Type |" in body
    assert "| iso | ext:recv | `f.ivy:3` | assertion |" in body
    # The header's Failed checks line counts them.
    assert "### Failed Checks\n" in body


# ---------------------------------------------------------------------------
# A fan-out: one row per distinct diagnostic, with its first three runs; a
# per-run table
# ---------------------------------------------------------------------------


def _load_failure() -> dict:
    return {
        "success": False,
        "diagnostic_count": 1,
        "diagnostics": [
            {
                "severity": "error",
                "file": "x.ivy",
                "line": 3,
                "message": "unknown type: ip.endpoint",
            }
        ],
        "error_summary": "x.ivy:3: unknown type: ip.endpoint",
        "check_results": {
            "total": 0,
            "passed": 0,
            "failed": 0,
            "isolate_summary": [],
            "failed_checks": [],
        },
        "raw_output": "",
        "duration_seconds": 1.0,
        "timed_out": False,
        "cannot_run": False,
    }


_RUNS = ("a", "b", "c", "d")


def _fan_out(tmp_path):
    """The real ``ivy_verify`` fan-out over four isolates that fail to load alike."""
    ivy_verify, _ = registered_verify_listing(tmp_path, list(_RUNS))
    stub = checks_by_isolate({name: _load_failure() for name in _RUNS})

    async def call():
        with (
            patch.object(IvyRunner, "check", stub),
            patch.object(ServerInterpreter, "importable", return_value=True),
        ):
            return await ivy_verify(relative_path="entry.ivy", fan_out=True)

    return asyncio.run(call())


def test_a_fan_out_states_a_shared_diagnostic_once_with_its_runs(tmp_path):
    text = reply_text(_fan_out(tmp_path))
    body = _body(text)
    rows = [line for line in body.splitlines() if "`x.ivy:3`" in line]
    assert len(rows) == 1, rows
    assert "| 4 | a, b, c +1 more |" in rows[0]
    assert "| Severity | Location | Message | Count | Seen in |" in body
    # The whole result keeps every run the row names.
    kept = _whole(tmp_path)
    assert kept["diagnostics"][0]["count"] == 4
    assert kept["diagnostics"][0]["seen_in"] == ["a", "b", "c", "d"]


def test_a_fan_out_tabulates_its_runs_and_drops_the_joined_summary(tmp_path):
    body = _body(reply_text(_fan_out(tmp_path)))
    assert "### Error Summary" not in body
    # The kept whole result is the shaped one.
    assert "error_summary" not in _whole(tmp_path)
    assert "| Isolate | Outcome | Detail |" in body
    # Each run's detail is the load diagnostic, which its row states once.
    for name in ("a", "b", "c", "d"):
        assert f"| {name} | FAIL | — |" in body
    assert body.count("unknown type: ip.endpoint") == 1


def test_shaping_twice_changes_nothing(tmp_path, monkeypatch):
    from ivy_lsp.mcp.tools import facts_once

    # A raw JSON reply is the handler's result before any shaping.
    monkeypatch.setenv("IVY_LSP_RAW_JSON", "1")
    reset_config()
    merged = _fan_out(tmp_path)
    assert isinstance(merged, dict) and "error_summary" in merged
    once = facts_once.shape("ivy_verify", copy.deepcopy(merged))
    assert "error_summary" not in once
    twice = facts_once.shape("ivy_verify", copy.deepcopy(once))
    assert twice == once


# ---------------------------------------------------------------------------
# ivy_diagnostics: a finding two layers report is one row; each total once
# ---------------------------------------------------------------------------


def _diagnostics_full() -> dict:
    same = {"severity": "warning", "file": "a.ivy", "line": 5, "message": "unused"}
    return {
        "success": True,
        "file": "a.ivy",
        "mode": "full",
        "diagnostics": [
            {**same, "source": "structural"},
            {**same, "source": "semantic"},
            {
                "severity": "error",
                "file": "a.ivy",
                "line": 9,
                "message": "bad",
                "source": "semantic",
            },
        ],
        "diagnostic_count": 3,
        "by_source": {"structural": 1, "semantic": 2},
        "error_count": 1,
        "warning_count": 2,
        "hint_count": 0,
        "info_count": 0,
        "layer_errors": [],
        "partial": False,
    }


def test_ivy_diagnostics_states_a_finding_two_layers_report_once():
    body = _body(_render("ivy_diagnostics", _diagnostics_full()))
    # The reply header names the file, so each row names its line alone.
    rows = [line for line in body.splitlines() if "| line 5 |" in line]
    assert len(rows) == 1, rows
    assert "| 2 | structural, semantic |" in rows[0]
    assert "a.ivy:" not in body
    assert "Issues (" not in body
    assert body.count("**Found**") == 1


# ---------------------------------------------------------------------------
# Coverage: tag warnings with their sites, gaps tables with marked cuts
# ---------------------------------------------------------------------------


def test_coverage_stats_tabulates_a_tag_warning_with_three_sites():
    stats = {
        "total": 10,
        "covered": 5,
        "coverage_percent": 50.0,
        "tag_warnings": [
            {
                "tag": "rfc4271:6.8",
                "kind": "coarse",
                "count": 5,
                "sites": [{"file": f"bgp/s{i}.ivy", "line": i} for i in range(1, 6)],
                "text": "is not an exact requirement ID.",
            }
        ],
    }
    text = _render("ivy_coverage", stats)
    body = _body(text)
    assert "| Tag | Kind | Count | Sites | Warning |" in body
    row = next(line for line in body.splitlines() if "rfc4271:6.8" in line)
    assert "| 5 |" in row
    assert "`bgp/s1.ivy:1`, `bgp/s2.ivy:2`, `bgp/s3.ivy:3` +2 more" in row
    assert "s4.ivy" not in text
    assert "The whole result" in text


def test_credit_tags_keeps_each_non_exact_site_and_tag_warnings_counts_them():
    from ivy_lsp.core.semantic.nodes import RfcAnnotation
    from ivy_lsp.core.semantic.rfc_annotations import credit_tags, tag_warnings

    keys = {"rfc4271:6.8.a", "rfc4271:6.8.b", "rfc4271:4.1"}
    annotations = [
        RfcAnnotation(id=f"s{i}.ivy:{i}:0", file=f"/w/s{i}.ivy", line=i, tags=[t])
        for i, t in enumerate(["rfc4271:6.8", "rfc4271:6.8", "rfc4271:9.9"], 1)
    ]
    credit = credit_tags(annotations, keys, protocol_lists_none=False)
    entries = tag_warnings(credit.non_exact_tags, keys, set())
    by_tag = {entry["tag"]: entry for entry in entries}
    assert by_tag["rfc4271:6.8"]["kind"] == "coarse"
    assert by_tag["rfc4271:6.8"]["count"] == 2
    assert by_tag["rfc4271:6.8"]["sites"] == [
        {"file": "/w/s1.ivy", "line": 1},
        {"file": "/w/s2.ivy", "line": 2},
    ]
    assert by_tag["rfc4271:9.9"]["kind"] == "unresolvable"
    # The tag and the count are columns: the text states neither again (it
    # names the requirements the tag expands to).
    assert "[rfc4271:6.8]" not in by_tag["rfc4271:6.8"]["text"]
    assert "site" not in by_tag["rfc4271:6.8"]["text"]
    assert by_tag["rfc4271:6.8"]["text"].startswith("is not an exact requirement ID")


def test_gaps_tables_carry_rfc_and_section_and_mark_a_cut_text():
    gaps = {
        "unguardedStateVars": [{"name": "hold", "file": "bgp/fsm.ivy"}],
        "uncoveredRfcRequirements": [
            {
                "id": "rfc4271:6.3:attr",
                "rfc": "rfc4271",
                "section": "6.3",
                "level": "MUST",
                "text": "A" * 200,
            }
        ],
        "orphanRequirements": [
            {
                "id": "r1",
                "kind": "require",
                "formulaText": "x",
                "file": "bgp/x.ivy",
                "line": 3,
                "reason": "Action 'y' not found in graph",
            }
        ],
        "summary": {
            "totalRfcReqs": 1,
            "uncoveredRfcCount": 1,
            "unguardedCount": 1,
            "orphanReqCount": 1,
        },
    }
    text = _render("ivy_coverage", gaps)
    body = _body(text)
    assert "| Id | Level | RFC | Section | Text |" in body
    row = next(line for line in body.splitlines() if "rfc4271:6.3:attr" in line)
    assert "| rfc4271 | 6.3 |" in row
    assert row.rstrip(" |").endswith("…")
    assert "| `r1` | require | `bgp/x.ivy:3` | Action 'y' not found in graph |" in body
    assert "| `hold` | `bgp/fsm.ivy` |" in body
    # The summary counts each list; the headings do not count them again.
    assert body.count("**Orphan requirements**: 1") == 1
    assert "### Orphan Requirements\n" in body
    assert "The whole result" in text


def test_an_id_list_stays_bullets():
    stats = {
        "total": 3,
        "covered": 1,
        "coverage_percent": 33.3,
        "uncovered_ids": ["rfc4271:1", "rfc4271:2"],
    }
    body = _body(_render("ivy_coverage", stats))
    assert "### Uncovered (2)\n- `rfc4271:1`\n- `rfc4271:2`" in body


# ---------------------------------------------------------------------------
# Results that state a field twice: assumptions, ivy_rfc, iut_test
# ---------------------------------------------------------------------------


def test_assumptions_state_each_axiom_once():
    axioms = [
        {"formula": "forall X. p(X) -> q(X)", "shape": "s1", "severity": "error"},
        {"formula": "r(a)", "shape": "s2", "severity": "info"},
    ]
    result = {
        "axioms": axioms,
        "errors": [axioms[0]],
        "trusted": False,
        "axiom_count": 2,
    }
    result["outcome"] = oc.make(
        "ivy_assumptions",
        oc.FAIL,
        reason="diagnostic_error",
        detail=(
            "1 of 2 axiom(s) make the generated tester unsolvable: "
            "forall X. p(X) -> q(X)"
        ),
        evidence_=oc.evidence("files", evaluated=1, refuted=1, subjects=["a.ivy"]),
    )
    text = _render("ivy_assumptions", result)
    assert "errors" not in result
    body = _body(text)
    # One table row; the header's Detail quotes it too.
    assert body.count("forall X. p(X) -> q(X)") == 1
    assert "**trusted**" not in body
    assert "**axiom_count**" not in body


def test_the_warning_the_detail_quotes_is_not_repeated():
    from ivy_lsp.mcp.tools import facts_once

    result = {
        "warnings": ["the first warning", "the section was cut at 40 lines"],
        "outcome": oc.make(
            "ivy_rfc",
            oc.PASS,
            detail="the section was cut at 40 lines",
            evidence_=oc.evidence("none", evaluated=1, discharged=1),
        ),
    }
    facts_once.shape("ivy_rfc", result)
    assert result["warnings"] == ["the first warning"]


def test_an_iut_error_is_its_stderr_last_line_and_the_stderr_is_stated_once(tmp_path):
    from tests.helpers.iut_tool import iut_test_tool, panther_root

    _root, submodule = panther_root(tmp_path)
    tool = iut_test_tool(str(submodule))
    failure = OSError("the first line\nthe middle line\ncould not start docker")
    with patch("shutil.which", return_value="/usr/bin/panther"):
        with patch("asyncio.create_subprocess_exec", side_effect=failure):
            result = asyncio.run(
                tool(protocol="bgp", test_name="t", iut_name="frr_bgp")
            )
    assert result["verdict"] == "error"
    assert result["error"] == "could not start docker"
    assert result["outcome"]["detail"] == "could not start docker"
    body = _body(_render("ivy_iut_test", result))
    assert body.count("the middle line") == 1
    assert "### Error\n" not in body


# ---------------------------------------------------------------------------
# The 2 MB cap names its total and keeps its uncut list
# ---------------------------------------------------------------------------


def test_the_size_cap_names_its_total_and_keeps_its_uncut_list(monkeypatch):
    from ivy_lsp.infra.utils import response_cap

    monkeypatch.setattr(response_cap, "MAX_RESPONSE_BYTES", 2000)
    rows = [{"x": "a" * 100} for _ in range(50)]
    response = response_cap.cap_response({"rows": list(rows)}, "rows")
    assert len(response["rows"]) < 50
    assert response["rows_total"] == 50
    assert "totalCount" not in response
    assert "truncated" not in response
    assert response[whole_result.UNCUT_KEY]["rows"] == rows


def test_a_response_under_the_cap_is_left_as_it_is():
    from ivy_lsp.infra.utils import response_cap

    response = {"rows": [1, 2, 3]}
    assert response_cap.cap_response(response, "rows") == {"rows": [1, 2, 3]}


# ---------------------------------------------------------------------------
# Tables elsewhere, the include summary, and the one cell primitive
# ---------------------------------------------------------------------------


def test_a_table_cell_escapes_pipes_and_newlines():
    lines = primitives.diag_table(
        [{"severity": "error", "file": "a.ivy", "line": 1, "message": "x|y\nz"}], 10
    )
    assert lines[0].splitlines()[-1] == "| error | `a.ivy:1` | x\\|y z |"


def test_the_include_summary_names_its_entry_points_and_most_included():
    data = {
        "mode": "includes",
        "total_files": 3,
        "entry_points": ["bgp_test.ivy"],
        "entry_point_count": 1,
        "most_included": [{"module": "bgp_types", "included_by_count": 2}],
        "detail": "summary",
        "hint": "Use detail='full' for the complete graph.",
    }
    body = _body(_render("ivy_analysis", data))
    assert "`bgp_test.ivy`" in body
    assert "| Module | Included by |" in body
    assert "| `bgp_types` | 2 |" in body


def test_extracted_requirements_render_as_a_table_with_a_marked_cut():
    data = {
        "requirements": [{"level": "MUST", "text": "B" * 200, "section": "4.2"}],
        "total": 1,
    }
    text = _render("ivy_extract_requirements", data)
    body = _body(text)
    assert "| Level | Section | Text |" in body
    row = next(line for line in body.splitlines() if "BBB" in line)
    assert row.rstrip(" |").endswith("…")


def test_manifest_validation_renders_as_a_table():
    data = {
        "all_valid": False,
        "results": [
            {
                "path": "bgp/rfc4271.yaml",
                "valid": False,
                "warnings": ["missing level"],
                "info": ["12 entries"],
            }
        ],
    }
    body = _body(_render("ivy_manifest", data))
    assert "| Status | Path | Notes |" in body
    assert "| invalid | `bgp/rfc4271.yaml` | missing level; (info) 12 entries |" in body


def test_dependency_nodes_and_edges_render_as_tables():
    data = {
        "mode": "dependencies",
        "nodes": [
            {"id": "n1", "label": "send", "type": "action"},
            {"id": "n2", "label": "recv", "type": "action"},
        ],
        "edges": [{"source": "n1", "target": "n2", "type": "calls"}],
    }
    body = _body(_render("ivy_visualize", data))
    assert "| Node | Type |" in body
    assert "| `send` | action |" in body
    assert "| Source | Target | Via |" in body
    assert "| `send` | `recv` | calls |" in body


# ---------------------------------------------------------------------------
# What the shaping leaves alone, and what it reads from the floor
# ---------------------------------------------------------------------------


def test_diagnostics_on_different_lines_stay_apart():
    from ivy_lsp.mcp.tools import facts_once

    result = {
        "diagnostics": [
            {"severity": "error", "file": "a.ivy", "line": 3, "message": "m"},
            {"severity": "error", "file": "a.ivy", "line": 4, "message": "m"},
        ]
    }
    facts_once.shape("ivy_compile", result)
    assert [d.get("count") for d in result["diagnostics"]] == [None, None]


def test_the_size_cap_writes_its_total_under_the_key_its_caller_names(monkeypatch):
    from ivy_lsp.infra.utils import response_cap

    monkeypatch.setattr(response_cap, "MAX_RESPONSE_BYTES", 2000)
    rows = [{"x": "a" * 100} for _ in range(50)]
    response = response_cap.cap_response(
        {"layers": rows}, "layers", total_key="total_layers"
    )
    assert response["total_layers"] == 50
    assert "layers_total" not in response


def test_an_error_envelope_is_left_as_it_is():
    from ivy_lsp.mcp.tools import facts_once

    envelope = {
        "success": False,
        "message": "the folder is read-only",
        "warnings": ["the folder is read-only"],
        "outcome": {"detail": "the folder is read-only"},
    }
    assert facts_once.shape("ivy_coverage", copy.deepcopy(envelope)) == envelope


def test_an_error_the_floor_states_is_said_once():
    body = _body(_render("ivy_propagation", {"error": "type 'frame' not found"}))
    assert "type 'frame' not found" not in body


def test_a_compile_failure_with_no_line_states_its_summary_once(tmp_path):
    from ivy_lsp.mcp.tools import facts_once

    result = _compile_failure()
    result["diagnostics"][0]["line"] = 0
    result["error_summary"] = "bgp_open.ivy: unresolved symbol hold_time"
    facts_once.shape("ivy_compile", result)
    assert "error_summary" not in result
