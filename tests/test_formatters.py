"""Tests for ivy_lsp.mcp.tools.formatters — markdown formatting layer."""

from __future__ import annotations

import logging
from unittest.mock import patch

import pytest

from ivy_lsp.mcp import outcome as oc
from ivy_lsp.mcp.outcome import parse_reply_header
from ivy_lsp.mcp.tools import formatters
from ivy_lsp.mcp.tools.formatters import (
    format_error,
    format_tool_body,
    format_tool_result,
    has_formatter,
)
from tests.helpers.mcp_helpers import get_mcp_app
from tests.helpers.pattern_fixtures import (
    entity_scaffold_call,
    pattern_call,
    rendered_text,
    write_protocol_file,
)

# ---------------------------------------------------------------------------
# format_error
# ---------------------------------------------------------------------------


class TestFormatError:
    def test_basic_error(self):
        md = format_error({"success": False, "message": "File not found: x.ivy"})
        assert "**Error**" in md
        assert "File not found: x.ivy" in md

    def test_error_with_note(self):
        md = format_error(
            {
                "success": False,
                "message": "Semantic model unavailable",
                "note": "LSP is still indexing.",
            }
        )
        assert "Semantic model unavailable" in md
        assert "LSP is still indexing." in md

    def test_timeout_error(self):
        md = format_error(
            {
                "success": False,
                "message": "Tool timed out after 180s",
                "timeout": True,
                "tool": "ivy_verify",
            }
        )
        assert "timed out" in md.lower()
        assert "ivy_verify" in md

    def test_error_summary_is_shown_when_it_is_the_only_message(self):
        """A failing ivy_verify sets error_summary and nothing else.

        verification.py fills error_summary from extract_error_summary(), whose
        job is exactly the one-liner this formatter wants. Reading only
        message/error rendered the most informative failure the server produces
        as the literal "Unknown error".
        """
        md = format_error(
            {
                "success": False,
                "error_summary": "ping_application.ivy:5: unknown type: ip.endpoint",
            }
        )
        assert "Unknown error" not in md
        assert "ping_application.ivy:5: unknown type: ip.endpoint" in md

    def test_explicit_message_and_summary_are_both_kept(self):
        """They say different things: the caller's framing and the diagnostic."""
        md = format_error(
            {
                "success": False,
                "message": "File not found: quic_packet.ivy",
                "error_summary": "quic_frame.ivy:3: module quic_packet not found",
            }
        )
        assert "File not found: quic_packet.ivy" in md
        assert "quic_frame.ivy:3: module quic_packet not found" in md

    def test_summary_is_not_repeated_when_it_is_the_message(self):
        md = format_error({"success": False, "error_summary": "boom"})
        assert md.count("boom") == 1

    def test_unknown_error_still_used_when_nothing_is_carried(self):
        assert "Unknown error" in format_error({"success": False})


class TestFailureRouting:
    """A domain failure must reach its own formatter, not the error one.

    ``success: False`` conflates an error envelope ("File not found") with a
    domain failure (a verification that ran and found errors). Routing both to
    ``format_error`` made ``_format_ivy_verify``'s entire failure path dead
    code -- ``## Verification: FAIL``, Diagnostics, Failed Checks and
    Counterexample only ever appear on a failure, and no failure reached it.
    """

    def _route(self, tool_name, data):
        from ivy_lsp.mcp.tools import _format_result

        return _format_result(tool_name, data)

    def test_verification_failure_renders_its_full_report(self):
        out = self._route(
            "ivy_verify",
            {
                "success": False,
                "duration_seconds": 1.5,
                "error_summary": "conn.ivy:45: invariant failed",
                "check_results": {
                    "total": 3,
                    "passed": 2,
                    "failed": 1,
                    "isolate_summary": [{"name": "conn", "passed": 2, "failed": 1}],
                    "failed_checks": [],
                },
                "diagnostics": [
                    {
                        "file": "conn.ivy",
                        "line": 45,
                        "severity": "error",
                        "message": "invariant conn_established failed",
                    }
                ],
                "outcome": oc.make("ivy_verify", oc.FAIL, reason="check_failed"),
            },
        )
        assert "## Verification: FAIL" in out
        assert "conn.ivy" in out
        assert "Unknown error" not in out

    def test_error_envelope_still_goes_to_format_error(self):
        """A `message` means there is no per-tool shape to render."""
        out = self._route(
            "ivy_verify",
            {"success": False, "message": "File not found: quic_packet.ivy"},
        )
        assert "**Error**" in out
        assert "File not found: quic_packet.ivy" in out
        assert "## Verification" not in out

    def test_failure_without_a_per_tool_formatter_goes_to_format_error(self):
        out = self._route("some_unregistered_tool", {"success": False, "detail": "x"})
        assert "**Error**" in out

    def test_success_is_unaffected(self):
        out = self._route(
            "ivy_verify",
            {
                "success": True,
                "duration_seconds": 0.5,
                "outcome": oc.make("ivy_verify", oc.PASS),
            },
        )
        assert "## Verification: PASS" in out


class TestTimeoutIsNotAFailure:
    """A timed-out run verified nothing, so it must not be labelled FAIL.

    Shapes taken from the observability archive: of 24 real captured failing
    ivy_verify/ivy_compile responses, two of the four distinct shapes are 900 s
    timeouts, whose own payload carries the warning "nothing verified (timed
    out, no isolate requested)" while the heading said FAIL.

    Every payload here is routed through `_with_verify_outcome` exactly as the
    handler does, so the assertions exercise `compute_verify_outcome`. Calling
    `_format_result` directly instead hands the formatter a dict with no
    outcome, which no production path does and whose heading names no status.
    """

    def _route(self, data):
        from ivy_lsp.mcp.tools import _format_result
        from ivy_lsp.mcp.tools.verification import _with_verify_outcome

        return _format_result("ivy_verify", _with_verify_outcome(dict(data), None))

    def test_timeout_renders_incomplete(self):
        out = self._route(
            {
                "success": False,
                "timed_out": True,
                "duration_seconds": 900.14,
                "error_summary": "Timed out after 900.0s",
                "check_results": {
                    "total": 0,
                    "passed": 0,
                    "failed": 0,
                    "isolate_summary": [],
                    "failed_checks": [],
                },
            }
        )
        assert "## Verification: INCOMPLETE" in out
        assert "FAIL" not in out.splitlines()[0]

    def test_timeout_with_partial_failed_checks_is_still_incomplete(self):
        """Partial output from a timed-out run is never trusted.

        verify_journal's docstring is explicit: a PASS derived from a partial
        summary would close an open counterexample falsely, so the whole run
        reaches no verdict regardless of what it collected. The heading follows
        that rule rather than inventing a softer one.
        """
        out = self._route(
            {
                "success": False,
                "timed_out": True,
                "duration_seconds": 900.05,
                "check_results": {
                    "total": 4,
                    "passed": 1,
                    "failed": 3,
                    "isolate_summary": [{"name": "this", "passed": 1, "failed": 3}],
                    "failed_checks": [],
                },
            }
        )
        assert "## Verification: INCOMPLETE" in out

    def test_a_completed_failure_is_still_fail(self):
        """A run that evaluated checks and saw one fail is a real FAIL."""
        out = self._route(
            {
                "success": False,
                "duration_seconds": 1.13,
                "error_summary": "conn.ivy:45: invariant failed",
                "check_results": {
                    "total": 3,
                    "passed": 2,
                    "failed": 1,
                    "isolate_summary": [{"name": "conn", "passed": 2, "failed": 1}],
                    "failed_checks": [],
                },
            }
        )
        assert "## Verification: FAIL" in out

    def test_a_run_that_failed_to_load_renders_fail(self):
        """A missing module is a defect in the model, so the heading says FAIL.

        The payload is the shape a check really returns here: `success`
        cleared by the error diagnostic, and `check_results` present but empty
        because no isolate header was ever printed. That empty summary is what
        made `run_aborted` answer True and label the run INCOMPLETE, which
        reads as a run worth retrying -- and retrying a missing module helps
        nobody.

        The earlier version of this test omitted `check_results`, a shape
        a check cannot produce. Without it the handler attaches no
        outcome, so nothing computes the verdict this test is about.
        """
        out = self._route(
            {
                "success": False,
                "duration_seconds": 1.13,
                "error_summary": "conn.ivy:27: module not found",
                "diagnostics": [
                    {
                        "file": "conn.ivy",
                        "line": 27,
                        "severity": "error",
                        "message": "module not found",
                        "source": "ivy_check",
                    }
                ],
                "diagnostic_count": 1,
                "check_results": {
                    "total": 0,
                    "passed": 0,
                    "failed": 0,
                    "isolate_summary": [],
                    "failed_checks": [],
                },
            }
        )
        assert "## Verification: FAIL" in out
        assert "conn.ivy:27" in out

    def test_pass_is_unaffected(self):
        out = self._route(
            {
                "success": True,
                "duration_seconds": 0.4,
                "check_results": {
                    "total": 2,
                    "passed": 2,
                    "failed": 0,
                    "isolate_summary": [{"name": "conn", "passed": 2, "failed": 0}],
                    "failed_checks": [],
                },
            }
        )
        assert "## Verification: PASS" in out


class TestHasFormatter:
    def test_registered_tool(self):
        from ivy_lsp.mcp.tools.formatters import has_formatter

        assert has_formatter("ivy_verify", {}) is True

    def test_unregistered_tool(self):
        from ivy_lsp.mcp.tools.formatters import has_formatter

        assert has_formatter("nope", {}) is False

    def test_multi_mode_tool_resolves_by_mode(self):
        """ivy_diagnostics registers per-mode formatters, not one callable."""
        from ivy_lsp.mcp.tools.formatters import has_formatter

        assert has_formatter("ivy_diagnostics", {"mode": "structural"}) is True
        assert has_formatter("ivy_diagnostics", {"mode": "not-a-mode"}) is False


# ---------------------------------------------------------------------------
# format_tool_result dispatch
# ---------------------------------------------------------------------------


class TestDispatch:
    def test_unknown_tool_falls_back_to_generic(self):
        md = format_tool_result("nonexistent_tool", {"key": "value"})
        assert parse_reply_header(md) is not None
        assert md.endswith("\n\n**key**: value")

    def test_known_tool_dispatches(self):
        md = format_tool_result(
            "ivy_verify",
            {
                "success": True,
                "duration_seconds": 1.23,
                "diagnostics": [],
                "outcome": oc.make("ivy_verify", oc.PASS),
            },
        )
        assert "Verification" in md
        assert "PASS" in md

    def test_formatter_crash_falls_back(self):
        """If a formatter raises, we get generic JSON rather than a crash."""
        # Pass data that would cause an error in the formatter
        # (None for something expecting dict, etc.)
        md = format_tool_result("ivy_coverage", None)  # type: ignore[arg-type]
        # Should not raise — falls back to generic
        assert md is not None


# ---------------------------------------------------------------------------
# The generic body
# ---------------------------------------------------------------------------


def _generic_body(data: dict) -> str:
    """The body of a reply whose tool has no formatter of its own."""
    return format_tool_body("a_tool_without_a_formatter", data)


class TestFormatGeneric:
    """The body of a tool with no formatter of its own is markdown, not JSON."""

    def test_renders_scalars_as_key_value_lines(self):
        md = _generic_body({"foo": "bar", "count": 42, "ok": True, "none": None})
        assert md == "**foo**: bar\n**count**: 42\n**ok**: True\n**none**: None"

    def test_strips_internal_fields(self):
        md = _generic_body({"visible": 1, "_internal": 2})
        assert "visible" in md
        assert "_internal" not in md

    def test_leaves_out_what_the_reply_header_states(self):
        md = _generic_body(
            {"outcome": {"status": "PASS"}, "preserved_output": "x", "kept": 1}
        )
        assert md == "**kept**: 1"

    def test_a_list_of_flat_rows_is_a_table(self):
        md = _generic_body({"rows": [{"a": 1, "b": "x|y"}, {"a": 2, "b": "z"}]})
        assert md == "### rows\n| a | b |\n| --- | --- |\n| 1 | x\\|y |\n| 2 | z |"

    def test_any_other_list_is_a_bullet_list(self):
        md = _generic_body({"names": ["a", "b"], "mixed": [{"a": 1}, {"b": 2}]})
        assert md == "### names\n- a\n- b\n\n### mixed\n- a=1\n- b=2"

    def test_an_empty_list_says_none(self):
        assert _generic_body({"rows": []}) == "### rows\n*(none)*"

    def test_a_nested_dict_is_a_section_of_its_own(self):
        md = _generic_body({"top": 1, "inner": {"deep": 2, "deeper": {"x": 3}}})
        assert md == "**top**: 1\n\n### inner\n**deep**: 2\n\n#### deeper\n**x**: 3"

    def test_multi_line_text_is_a_code_block(self):
        md = _generic_body({"log": "line one\nline two"})
        assert md == "### log\n```\nline one\nline two\n```"

    def test_empty_dict(self):
        assert _generic_body({}) == "*(no fields)*"


# ---------------------------------------------------------------------------
# ivy_verify
# ---------------------------------------------------------------------------


class TestVerifyFormatter:
    def test_pass(self):
        md = format_tool_result(
            "ivy_verify",
            {
                "success": True,
                "duration_seconds": 2.31,
                "diagnostics": [],
                "cached": True,
                "outcome": oc.make("ivy_verify", oc.PASS),
            },
        )
        assert "## Verification: PASS" in md
        assert "2.31s" in md
        assert "cached" in md.lower()

    def test_fail_with_diagnostics(self):
        md = format_tool_result(
            "ivy_verify",
            {
                "success": False,
                "duration_seconds": 5.12,
                "diagnostics": [
                    {
                        "file": "quic_types.ivy",
                        "line": 42,
                        "severity": "error",
                        "message": "type mismatch",
                    }
                ],
                "error_summary": "1 error found",
                "counterexample_trace": "step 0: x = 0\nstep 1: x = 1",
                "outcome": oc.make("ivy_verify", oc.FAIL, reason="check_failed"),
            },
        )
        assert "FAIL" in md
        assert "quic_types.ivy:42" in md
        assert "type mismatch" in md
        assert "Counterexample" in md
        assert "step 0" in md

    def test_with_isolate(self):
        md = format_tool_result(
            "ivy_verify",
            {
                "success": True,
                "duration_seconds": 1.0,
                "diagnostics": [],
                "isolate": "quic_connection",
                "outcome": oc.make("ivy_verify", oc.PASS),
            },
        )
        assert "quic_connection" in md

    def test_warnings_section(self):
        md = format_tool_result(
            "ivy_verify",
            {
                "success": True,
                "duration_seconds": 1.0,
                "diagnostics": [],
                "warnings": [
                    "verify_result not journalled: no active workflow for protocol bgp"
                ],
                "outcome": oc.make("ivy_verify", oc.PASS),
            },
        )
        said = "verify_result not journalled: no active workflow for protocol bgp"
        assert md.count(said) == 1
        assert f"> **Warning**: {said}" in md.splitlines()


# ---------------------------------------------------------------------------
# ivy_compile
# ---------------------------------------------------------------------------


class TestCompileFormatter:
    @pytest.mark.parametrize("status", ["PASS", "FAIL", "INCOMPLETE", "ERROR"])
    @pytest.mark.parametrize("success", [True, False])
    def test_the_heading_is_the_outcomes_status(self, success, status):
        md = format_tool_result(
            "ivy_compile", {"success": success, "outcome": {"status": status}}
        )
        assert f"## Compilation: {status}" in md.splitlines()

    def test_success(self):
        md = format_tool_result(
            "ivy_compile",
            {
                "success": True,
                "outcome": {"status": "PASS"},
                "duration_seconds": 45.3,
                "diagnostics": [],
                "target": "test",
            },
        )
        assert "## Compilation: PASS" in md
        assert "test" in md


# ---------------------------------------------------------------------------
# ivy_model_info
# ---------------------------------------------------------------------------

_SHOWN = {
    "success": True,
    "diagnostics": [],
    "diagnostic_count": 0,
    "error_summary": None,
    "raw_output": "type t\nrelation r",
    "duration_seconds": 0.5,
}
_SHOWN_HEADER = (
    "**Outcome**: PASS\n"
    "**Evidence**: none, 1 evaluated, 1 discharged, 0 refuted, 0 skipped\n"
    "**Contract**: 1.0.0\n"
    "**Success**: true\n"
    "**Duration**: 0.50s\n"
    "\n"
    "## Model Info\n"
)
_SHOWN_MODEL = "\n```ivy\ntype t\nrelation r\n```"


class TestModelInfoFormatter:
    """The whole reply, so that what it shows and what it leaves out both count."""

    def test_a_call_with_no_redirect_names_no_other_file(self):
        md = format_tool_result("ivy_model_info", _SHOWN)
        assert md == _SHOWN_HEADER + _SHOWN_MODEL

    def test_a_redirect_names_both_files_above_the_model(self):
        md = format_tool_result(
            "ivy_model_info",
            {
                **_SHOWN,
                "redirected_from": "minip/ping_time.ivy",
                "redirected_to": "minip/ping_client_test.ivy",
            },
        )
        assert md == (
            _SHOWN_HEADER + "**Redirected**: ran on `minip/ping_client_test.ivy`, "
            "which includes the file asked for, `minip/ping_time.ivy`\n" + _SHOWN_MODEL
        )

    @pytest.mark.parametrize(
        "raw_output, shown",
        [
            ("b.ivy: line 3: error: unknown type: t", True),
            ("", False),
        ],
        ids=["error text", "no text"],
    )
    def test_a_redirected_run_that_failed_claims_no_model(self, raw_output, shown):
        """The error is the other file's, and no model stands below the line."""
        md = format_tool_result(
            "ivy_model_info",
            {
                **_SHOWN,
                "success": False,
                "raw_output": raw_output,
                "redirected_from": "a.ivy",
                "redirected_to": "b.ivy",
            },
        )
        assert md.endswith(
            "## Model Info\n"
            "**Redirected**: ran on `b.ivy`, which includes the file asked for, "
            "`a.ivy`" + (f"\n\n```ivy\n{raw_output}\n```" if shown else "")
        )

    @pytest.mark.parametrize(
        "redirected",
        [{}, {"redirected_from": "a.ivy", "redirected_to": "b.ivy"}],
        ids=["shown as itself", "redirected"],
    )
    def test_a_deep_index_that_ended_early_is_said(self, redirected):
        """Said with no redirect too: the lookup read what the index had read."""
        md = format_tool_result(
            "ivy_model_info",
            {
                **_SHOWN,
                **redirected,
                "deep_index_ended_early": {"reread": 0, "of": 2},
            },
        )
        line = (
            "**Deep index ended early**: 0 of 2 test entry points and "
            "verification harnesses re-read\n"
        )
        assert md.endswith(line + _SHOWN_MODEL)
        assert ("**Redirected**" in md) == bool(redirected)


# ---------------------------------------------------------------------------
# ivy_diagnostics
# ---------------------------------------------------------------------------


class TestDiagnosticsFormatter:
    def test_structural_mode(self):
        md = format_tool_result(
            "ivy_diagnostics",
            {
                "success": True,
                "file": "test.ivy",
                "mode": "structural",
                "diagnostics": [],
                "diagnostic_count": 0,
                "error_count": 0,
                "warning_count": 0,
                "hint_count": 0,
                "info_count": 0,
            },
        )
        assert "structural" in md
        assert "test.ivy" in md

    def test_full_mode_with_issues(self):
        md = format_tool_result(
            "ivy_diagnostics",
            {
                "success": True,
                "file": "test.ivy",
                "mode": "full",
                "diagnostics": [
                    {
                        "line": 1,
                        "severity": "error",
                        "message": "bad",
                        "source": "lexer",
                    }
                ],
                "diagnostic_count": 1,
                "error_count": 1,
                "warning_count": 0,
                "hint_count": 0,
                "info_count": 0,
                "by_source": {"lexer": 1},
                "layer_errors": [],
                "partial": False,
            },
        )
        assert "1 error" in md
        assert "lexer" in md


# ---------------------------------------------------------------------------
# ivy_diagnostics (mode="dashboard")
# ---------------------------------------------------------------------------


class TestDashboardFormatter:
    def test_basic(self):
        md = format_tool_result(
            "ivy_diagnostics",
            {
                "mode": "dashboard",
                "success": True,
                "total_files": 10,
                "verified": 5,
                "failed": 2,
                "pending": 3,
                "cache_size": 7,
                "cache_max": 100,
                "verified_files": ["a.ivy", "b.ivy"],
                "failed_files": ["c.ivy"],
            },
        )
        assert "Dashboard" in md
        assert "10" in md
        assert "a.ivy" in md


# ---------------------------------------------------------------------------
# ivy_analysis (mode="includes")
# ---------------------------------------------------------------------------


class TestIncludeGraphFormatter:
    def test_single_file(self):
        md = format_tool_result(
            "ivy_analysis",
            {
                "mode": "includes",
                "file": "quic_types.ivy",
                "includes": [{"module": "quic_base", "resolved_path": "quic_base.ivy"}],
                "included_by": ["quic_packet.ivy"],
                "transitive_includes": ["quic_base"],
            },
        )
        assert "quic_types.ivy" in md
        assert "quic_base" in md
        assert "Included By" in md

    def test_full_graph(self):
        md = format_tool_result(
            "ivy_analysis",
            {
                "mode": "includes",
                "files": {"a.ivy": {"includes": ["b"]}, "b.ivy": {"includes": []}},
                "total_files": 2,
            },
        )
        assert "full workspace" in md
        assert "2" in md


# ---------------------------------------------------------------------------
# ivy_status (mode="capabilities")
# ---------------------------------------------------------------------------


class TestCapabilitiesFormatter:
    def test_all_available(self):
        md = format_tool_result(
            "ivy_status",
            {
                "mode": "capabilities",
                "success": True,
                "cli_tools": {
                    "ivy_check": True,
                    "ivyc": True,
                    "ivy_show": False,
                },
            },
        )
        assert "[+] `ivy_check`" in md
        assert "[-] `ivy_show`" in md

    def test_engine_section(self):
        md = format_tool_result(
            "ivy_status",
            {"mode": "capabilities", "success": True, "engine": _ENGINE_COMPARED},
        )
        assert "### Engine" in md
        for line in _ENGINE_COMPARED_LINES:
            assert f"- {line}" in md

    def test_no_engine_section_without_the_field(self):
        md = format_tool_result(
            "ivy_status", {"mode": "capabilities", "success": True, "cli_tools": {}}
        )
        assert "### Engine" not in md


# An ivy_status engine section: this server live, the Language Server pinned.
_ENGINE_COMPARED = {
    "told": True,
    "mode": "live-optin",
    "commit": "a" * 40,
    "uncommitted": 3,
    "language_server": {
        "route": "own",
        "port": 19850,
        "reported": True,
        "engine": {
            "told": True,
            "mode": "pinned",
            "commit": "b" * 40,
            "uncommitted": 0,
        },
    },
    "comparison": "different commits",
    "note": "the commit comparison does not cover uncommitted engine files "
    "running live on this server",
}
_ENGINE_COMPARED_LINES = (
    "**This server**: live-optin, commit " + "a" * 40 + ", uncommitted 3",
    "**Language Server**: own route, port 19850: pinned, commit " + "b" * 40,
    "**Comparison**: different commits",
    "**Note**: the commit comparison does not cover uncommitted engine files "
    "running live on this server",
)


class TestEngineSection:
    """Each state of the engine section renders in words, in both modes."""

    @staticmethod
    def _render(mode: str, engine: dict) -> str:
        return format_tool_result(
            "ivy_status", {"mode": mode, "success": True, "engine": engine}
        )

    @pytest.mark.parametrize("mode", ["capabilities", "health"])
    def test_not_told_and_no_route(self, mode):
        md = self._render(
            mode,
            {
                "told": False,
                "language_server": None,
                "comparison": "cannot compare: no Language Server holds this "
                "session's route",
            },
        )
        assert "**This server**: not told" in md
        assert "**Language Server**: none" in md
        assert (
            "**Comparison**: cannot compare: no Language Server holds this "
            "session's route"
        ) in md
        assert "Note" not in md

    @pytest.mark.parametrize("mode", ["capabilities", "health"])
    def test_unknown_commit_and_count_not_reported(self, mode):
        md = self._render(
            mode,
            {
                "told": True,
                "mode": "live-fallback",
                "commit": None,
                "uncommitted": None,
                "snapshot_error": "git archive failed",
                "language_server": {
                    "route": "slot",
                    "port": 19851,
                    "reported": False,
                    "engine": None,
                },
                "comparison": "cannot compare: the Language Server's /health does "
                "not report its engine",
            },
        )
        assert (
            "**This server**: live-fallback, commit unknown, uncommitted not reported"
        ) in md
        assert "**Language Server**: slot route, port 19851: not reported" in md

    @pytest.mark.parametrize("mode", ["capabilities", "health"])
    def test_a_report_that_cannot_be_read(self, mode):
        md = self._render(
            mode,
            {
                "told": True,
                "mode": "pinned",
                "commit": "a" * 40,
                "uncommitted": 0,
                "language_server": {
                    "route": "own",
                    "port": 19850,
                    "reported": True,
                    "engine": None,
                },
                "comparison": "cannot compare: the Language Server's engine report "
                "cannot be read",
            },
        )
        assert "**Language Server**: own route, port 19850: cannot be read" in md

    @pytest.mark.parametrize("mode", ["capabilities", "health"])
    def test_a_language_server_not_told(self, mode):
        md = self._render(
            mode,
            {
                "told": True,
                "mode": "pinned",
                "commit": "a" * 40,
                "uncommitted": 0,
                "language_server": {
                    "route": "own",
                    "port": 19850,
                    "reported": True,
                    "engine": {"told": False},
                },
                "comparison": "cannot compare: the Language Server was not told its "
                "engine",
            },
        )
        assert "**Language Server**: own route, port 19850: not told" in md

    def test_a_language_server_whose_commit_is_unknown(self):
        engine = dict(_ENGINE_COMPARED)
        engine["language_server"] = {
            "route": "own",
            "port": 19850,
            "reported": True,
            "engine": {"told": True, "mode": "live-optin", "commit": None},
        }
        md = self._render("health", engine)
        assert (
            "**Language Server**: own route, port 19850: live-optin, commit unknown"
        ) in md

    @pytest.mark.parametrize("mode", ["capabilities", "health"])
    def test_a_language_server_told_without_a_mode(self, mode):
        engine = dict(_ENGINE_COMPARED)
        engine["language_server"] = {
            "route": "own",
            "port": 19850,
            "reported": True,
            "engine": {"told": True, "commit": "b" * 40},
        }
        md = self._render(mode, engine)
        assert "**Language Server**: own route, port 19850: told without a mode" in md
        assert "None" not in md


# ---------------------------------------------------------------------------
# ivy_coverage
# ---------------------------------------------------------------------------


class TestCoverageFormatter:
    def test_stats_mode(self):
        md = format_tool_result(
            "ivy_coverage",
            {
                "total": 97,
                "covered": 58,
                "uncovered": 39,
                "coverage_percent": 59.8,
                "by_level": {
                    "MUST": {
                        "total": 55,
                        "covered": 40,
                        "uncovered": 15,
                        "coverage_percent": 72.7,
                    },
                    "SHOULD": {
                        "total": 30,
                        "covered": 15,
                        "uncovered": 15,
                        "coverage_percent": 50.0,
                    },
                },
                "uncovered_ids": ["rfc9000:4.1:1", "rfc9000:4.2:3"],
            },
        )
        assert "Coverage Statistics" in md
        assert "59.8%" in md
        assert "MUST" in md
        assert "rfc9000:4.1:1" in md

    def test_stats_says_what_the_user_said_of_the_read_backs(self):
        """On stdio the text is all its reader gets."""
        stats = {"total": 9, "covered": 6, "coverage_percent": 66.7}
        counts = {"confirmed": 3, "disputed": 1, "unconfirmed": 2}
        said = "Of these, by their read-backs: 3 confirmed, 1 disputed, 2 unconfirmed"

        lines = format_tool_body("ivy_coverage", {**stats, **counts}).splitlines()

        assert lines[lines.index("6/9 requirements covered") + 1] == said
        # A result without the three says nothing of them.
        assert "read-backs" not in format_tool_body("ivy_coverage", stats)

    def test_matrix_mode(self):
        md = format_tool_result(
            "ivy_coverage",
            {
                "total_requirements": 10,
                "covered": 5,
                "uncovered": 5,
                "matrix": [
                    {
                        "id": "rfc9000:4.1:1",
                        "level": "MUST",
                        "covered": True,
                        "assertions": [{"file": "test.ivy", "line": 10}],
                    }
                ],
            },
        )
        assert "Traceability Matrix" in md
        assert "rfc9000:4.1:1" in md

    def test_diff_mode(self):
        md = format_tool_result(
            "ivy_coverage",
            {
                "baseline_coverage_percent": 50.0,
                "current_coverage_percent": 60.0,
                "delta_percent": 10.0,
                "delta_direction": "improved",
                "summary": "Coverage improved by 10.0% (5 recovered)",
                "recovered": ["r1", "r2"],
                "new_gaps": [],
                "unchanged_covered": 40,
                "unchanged_uncovered": 30,
            },
        )
        assert "improved" in md
        assert "10.0%" in md
        assert "Recovered" in md

    def test_gaps_mode(self):
        md = format_tool_result(
            "ivy_coverage",
            {
                "summary": {
                    "totalRfcReqs": 97,
                    "uncoveredRfcCount": 39,
                    "unguardedCount": 5,
                },
                "unguardedStateVars": [{"name": "conn_state", "file": "quic.ivy"}],
                "uncoveredRfcRequirements": [
                    {"id": "rfc9000:4.1", "level": "MUST", "text": "Something"}
                ],
            },
        )
        assert "Coverage Gaps" in md
        assert "conn_state" in md
        assert "rfc9000:4.1" in md
        assert "instance expansion" not in md

    def test_gaps_marks_an_instance_expansion_and_names_it_in_full(self):
        md = format_tool_result(
            "ivy_coverage",
            {
                "summary": {"unguardedCount": 2, "unguardedExpansionCount": 1},
                "unguardedStateVars": [
                    {
                        "name": name.rpartition(".")[2],
                        "qualifiedName": name,
                        "file": "quic.ivy",
                        "expansion": expansion,
                    }
                    for name, expansion in (("own", False), ("v1.cnt", True))
                ],
            },
        )
        assert "**Unguarded state vars**: 2" in md
        assert "**Of these, instance expansions (listed last)**: 1" in md
        assert "| `own` | `quic.ivy` |" in md
        assert "| `v1.cnt` (instance expansion) | `quic.ivy` |" in md


# ---------------------------------------------------------------------------
# ivy_extract_requirements
# ---------------------------------------------------------------------------


class TestExtractRequirementsFormatter:
    def test_structured(self):
        md = format_tool_result(
            "ivy_extract_requirements",
            {
                "requirements": [
                    {"text": "An endpoint MUST do X.", "level": "MUST", "offset": 0},
                ],
                "total": 1,
                "by_level": {"MUST": 1},
            },
        )
        assert "Extracted Requirements" in md
        assert "MUST" in md

    def test_manifest(self):
        md = format_tool_result(
            "ivy_extract_requirements",
            {
                "yaml": "rfc: RFC9000\nrequirements:\n  rfc9000:1:\n    level: MUST\n",
                "total_requirements": 1,
                "by_level": {"MUST": 1},
                "suggested_path": "protocol-testing/quic/rfc9000_requirements.yaml",
            },
        )
        assert "Generated Manifest" in md
        assert "```yaml" in md
        assert "rfc9000" in md


# ---------------------------------------------------------------------------
# ivy_manifest
# ---------------------------------------------------------------------------


class TestManifestFormatter:
    def test_info(self):
        md = format_tool_result(
            "ivy_manifest",
            {
                "manifests": [
                    {
                        "path": "protocol-testing/quic/rfc9000_requirements.yaml",
                        "protocol": "quic",
                        "requirements": 97,
                        "has_metadata": True,
                        "warnings": 0,
                    }
                ],
                "total_manifests": 1,
                "protocols_without_manifests": [],
            },
        )
        assert "Manifest Info" in md
        assert "quic" in md

    def test_validate(self):
        md = format_tool_result(
            "ivy_manifest",
            {
                "results": [
                    {"path": "rfc9000.yaml", "warnings": [], "valid": True},
                    {
                        "path": "rfc9001.yaml",
                        "warnings": ["Missing field"],
                        "valid": False,
                    },
                ],
                "total_manifests": 2,
                "all_valid": False,
            },
        )
        assert "Validation" in md
        assert "Issues found" in md
        assert "| valid | `rfc9000.yaml` | — |" in md
        assert "| invalid | `rfc9001.yaml` | Missing field |" in md

    def test_validate_prints_information_apart_from_warnings(self):
        md = format_tool_result(
            "ivy_manifest",
            {
                "results": [
                    {
                        "path": "protocol-testing/t/t_requirements.yaml",
                        "warnings": ["t:1: text not found in section 1 of RFC9999"],
                        "info": ["Source unrecorded"],
                        "valid": False,
                    }
                ],
                "total_manifests": 1,
                "all_valid": False,
            },
        )
        # The warning first, then the information, marked apart.
        assert (
            "| invalid | `protocol-testing/t/t_requirements.yaml` | "
            "t:1: text not found in section 1 of RFC9999; (info) Source unrecorded |"
        ) in md.splitlines()

    @pytest.mark.parametrize("warnings", [["manifest left out, a: x"], []])
    def test_refresh_prints_its_warnings(self, warnings):
        reply = {
            "rfc_source": "RFC9999",
            "new_requirements_found": 1,
            "current_manifest_ids": 1,
            "by_level": {"MUST": 1},
            "source_hash": "",
        }
        md = format_tool_body("ivy_manifest", {**reply, "warnings": warnings})
        plain = format_tool_body("ivy_manifest", reply)
        printed = [line for w in warnings for line in ("", f"> **Warning**: {w}", "")]
        heading, *rest = plain.splitlines()
        assert md.splitlines() == [heading, *printed, *rest]


# ---------------------------------------------------------------------------
# ivy_patterns
# ---------------------------------------------------------------------------

_FORMATTERS_LOGGER = "ivy_lsp.mcp.tools.formatters"

_SHOWING_FIFTY_OF_SIXTY_ROWS = (
    "*(showing 50 of 60 rows; `pattern=<kind>` keeps one kind)*"
)


def _assert_set_apart_from_the_table(md: str, line: str) -> None:
    # GFM ends a table only at a blank line: an unseparated line becomes a row.
    assert f" |\n\n{line}" in md, md


def _assert_no_fallback(caplog) -> None:
    messages = [record.getMessage() for record in caplog.records]
    assert [m for m in messages if "falling back" in m] == []


def _assert_a_formatter_for_each_mode(tool: str, modes: list[str]) -> None:
    """Each mode's body opens with a heading of its own; another mode has none.

    A reply that names its mode alone is enough: the generic body it would
    otherwise get opens with no heading.
    """
    assert all(has_formatter(tool, {"mode": mode}) for mode in modes)
    assert not has_formatter(tool, {"mode": "no_such_mode"})
    openings = [format_tool_body(tool, {"mode": m}).splitlines()[0] for m in modes]
    assert all(opening.startswith("## ") for opening in openings), openings
    assert len(set(openings)) == len(modes), openings


async def _render_patterns(tmp_path, caplog, args: dict) -> tuple[str, dict]:
    """Call the registered tool: the markdown a client gets, and the reply.

    The reply's dict rides only the delegated HTTP hop, so the call is answered
    as on that hop; its markdown is the same text a stdio client gets.
    """
    mcp = get_mcp_app(workspace_root=str(tmp_path))
    with (
        caplog.at_level(logging.WARNING, logger=_FORMATTERS_LOGGER),
        patch(
            "ivy_lsp.mcp.tools.full_output.arrived_from_another_process",
            return_value=True,
        ),
    ):
        result = await mcp.call_tool("ivy_patterns", args)
    _assert_no_fallback(caplog)
    return rendered_text(result), result.structuredContent


def _render_reply(caplog, reply: dict) -> str:
    """Render a reply built in the tool's shape, as the wrapper does."""
    with caplog.at_level(logging.WARNING, logger=_FORMATTERS_LOGGER):
        md = format_tool_result("ivy_patterns", reply)
    _assert_no_fallback(caplog)
    return md


def _analyze_reply(rows: int, **cut) -> dict:
    """An analyze reply of *rows* rows, ``mode`` stamped as the tool stamps it."""
    return {
        "success": True,
        "protocol": "bigp",
        "mode": "analyze",
        "summary": {"monitors": cut.get("patterns_total", rows)},
        "patterns": [
            {
                "kind": "monitors",
                "name": f"row{i:02d}",
                "file": "protocol-testing/bigp/bigp_stack/bigp_behavior.ivy",
                "line": i + 1,
                "details": {},
            }
            for i in range(rows)
        ],
        **cut,
    }


def _validate_reply(issues: int) -> dict:
    """A validate reply: one issue in three is info, the rest warnings."""
    return {
        "success": True,
        "protocol": "bigp",
        "mode": "validate",
        "summary": {"monitors": issues},
        "issues": [
            {
                "severity": "info" if i % 3 == 0 else "warning",
                "pattern": "monitors",
                "message": f"issue{i:02d} | detail",
                "file": None,
                "line": 0,
                "related": f"act{i:02d}",
            }
            for i in range(issues)
        ],
        "issue_count": issues,
    }


def _validate_reply_with(*severities: str) -> dict:
    """A validate reply with one issue of each severity given, in that order."""
    reply = _validate_reply(len(severities))
    for issue, severity in zip(reply["issues"], severities):
        issue["severity"] = severity
    return reply


class TestPatternsFormatter:
    """Each mode's markdown, from the reply the registered tool returns."""

    @pytest.mark.asyncio
    async def test_validate_shows_every_issue(self, tmp_path, caplog):
        md, reply = await _render_patterns(
            tmp_path, caplog, pattern_call(tmp_path, "validate")
        )

        assert reply["issue_count"] == 3
        assert "## Pattern Validation: `linep`" in md
        assert "**Issues**: 3 (1 warning, 2 info)" in md
        assert "| Severity | Pattern | Message | File | Line | Related |" in md
        frame = "`protocol-testing/linep/linep_stack/linep_frame.ivy`"
        assert (
            "| info | serdes | Serdes instance 'ser' references serializer 'pkt_ser' "
            f"not found in analyzed files | {frame} | 7 | `pkt_ser` |"
        ) in md
        assert (
            "| info | serdes | Serdes instance 'ser' references deserializer "
            f"'pkt_deser' not found in analyzed files | {frame} | 7 | `pkt_deser` |"
        ) in md
        # The monitor check names no file: its cell is a dash.
        assert (
            "| warning | monitors | Exported action 'send' has no before, after "
            "or around monitor | — | 0 | `send` |"
        ) in md
        assert "showing" not in md

    @pytest.mark.asyncio
    async def test_analyze_shows_every_row_and_the_counts(self, tmp_path, caplog):
        md, reply = await _render_patterns(
            tmp_path, caplog, pattern_call(tmp_path, "analyze")
        )

        assert len(reply["patterns"]) == 6
        assert "## Pattern Analysis: `linep`" in md
        assert "| Kind | Count |" in md
        for kind, count in reply["summary"].items():
            assert f"| {kind} | {count} |" in md
        assert "| Kind | Name | File | Line |" in md
        for row in reply["patterns"]:
            assert (
                f"| {row['kind']} | `{row['name']}` | `{row['file']}` | {row['line']} |"
            ) in md
        assert "instances" not in md
        assert "showing" not in md

    @pytest.mark.asyncio
    async def test_compare_renders_each_kinds_two_counts(self, tmp_path, caplog):
        md, reply = await _render_patterns(
            tmp_path, caplog, pattern_call(tmp_path, "compare")
        )

        assert len(reply["patterns"]) == 7
        assert "## Pattern Comparison: `linep` vs `otherp`" in md
        assert "| Kind | linep | otherp | Delta |" in md
        for kind, counts in reply["patterns"].items():
            assert (
                f"| {kind} | {counts['count_a']} | {counts['count_b']} "
                f"| {counts['delta']} |"
            ) in md
        assert "```json" not in md

    @pytest.mark.asyncio
    async def test_a_protocol_with_no_patterns(self, tmp_path, caplog):
        write_protocol_file(tmp_path, "emptyp", "emptyp_types.ivy", "#lang ivy1.7\n")
        analyze, _ = await _render_patterns(
            tmp_path, caplog, {"protocol": "emptyp", "mode": "analyze"}
        )
        validate, _ = await _render_patterns(
            tmp_path, caplog, {"protocol": "emptyp", "mode": "validate"}
        )

        assert "No pattern rows in this reply." in analyze
        assert "**Issues**: 0" in validate
        assert "No issues found." in validate

    @pytest.mark.asyncio
    async def test_a_filter_that_keeps_no_row(self, tmp_path, caplog):
        """``pattern=`` filters the rows, not ``summary``: other counts stay."""
        args = {**pattern_call(tmp_path, "analyze"), "pattern": "shim"}
        md, reply = await _render_patterns(tmp_path, caplog, args)

        assert reply["patterns"] == []
        assert reply["summary"]["serdes"] == 1
        assert "| serdes | 1 |" in md
        _assert_set_apart_from_the_table(md, "No pattern rows in this reply.")
        assert "detected" not in md

    def test_analyze_shows_fifty_rows_and_the_count_line(self, caplog):
        md = _render_reply(caplog, _analyze_reply(60))

        assert md.count("| monitors | `row") == 50
        assert "`row49`" in md
        assert "`row50`" not in md
        _assert_set_apart_from_the_table(md, _SHOWING_FIFTY_OF_SIXTY_ROWS)

    def test_analyze_cut_by_the_size_cap_counts_every_row(self, caplog):
        md = _render_reply(caplog, _analyze_reply(10, patterns_total=3000))

        assert md.count("| monitors | `row") == 10
        _assert_set_apart_from_the_table(
            md, "*(showing 10 of 3000 rows; `pattern=<kind>` keeps one kind)*"
        )
        none_kept = _render_reply(caplog, _analyze_reply(0, patterns_total=7))
        _assert_set_apart_from_the_table(
            none_kept, "*(showing 0 of 7 rows; `pattern=<kind>` keeps one kind)*"
        )
        assert "No pattern rows in this reply." not in none_kept

    def test_validate_shows_fifty_issues_and_the_count_line(self, caplog):
        md = _render_reply(caplog, _validate_reply(60))

        assert "**Issues**: 60 (40 warning, 20 info)" in md
        assert md.count("| monitors | issue") == 50
        # A `|` inside a cell is escaped, so it cannot end the cell.
        assert "| issue00 \\| detail | — | 0 | `act00` |" in md
        assert "issue49" in md
        assert "issue50" not in md
        _assert_set_apart_from_the_table(md, "*(showing 50 of 60 issues)*")
        assert "pattern=" not in md

    def test_validate_counts_each_severity_in_order(self, caplog):
        known = _render_reply(caplog, _validate_reply_with("info", "warning", "error"))
        assert "**Issues**: 3 (1 error, 1 warning, 1 info)" in known

        # Any other severity follows, as first seen, so the parts sum to the total.
        every = _render_reply(
            caplog,
            _validate_reply_with("notice", "info", "hint", "warning", "error"),
        )
        assert "**Issues**: 5 (1 error, 1 warning, 1 info, 1 notice, 1 hint)" in every

    def test_each_mode_resolves_to_a_distinct_formatter(self):
        _assert_a_formatter_for_each_mode(
            "ivy_patterns", ["analyze", "validate", "compare", "check", "scaffold"]
        )

    def test_check_mode(self):
        md = format_tool_result(
            "ivy_patterns",
            {
                "mode": "check",
                "protocol": "quic",
                "completeness_score": 71,
                "total_layers": 14,
                "present": 10,
                "missing": 4,
                "total_ivy_files": 50,
                "has_manifest": True,
                "layers_present": [{"layer": "types", "files": ["quic_types.ivy"]}],
                "layers_missing": ["recovery"],
                "suggestions": [
                    {
                        "layer": "recovery",
                        "priority": "medium",
                        "suggestion": "Add recovery layer",
                    }
                ],
            },
        )
        assert "Pattern Check" in md
        assert "71.0%" in md
        assert "recovery" in md


# ---------------------------------------------------------------------------
# ivy_quality
# ---------------------------------------------------------------------------


class TestQualityFormatter:
    def test_gate_passed(self):
        md = format_tool_result(
            "ivy_quality",
            {
                "protocol": "quic",
                "gate_level": "minimal",
                "passed": True,
                "checks_passed": 3,
                "checks_total": 3,
                "checks": [
                    {
                        "check": "lang_header",
                        "level": "minimal",
                        "passed": True,
                        "detail": "All files have #lang header",
                    }
                ],
            },
        )
        assert "PASSED" in md
        assert "3/3" in md

    _FRAME = "/ws/protocol-testing/minip/minip_stack/ping_frame.ivy"
    _HINT = "This looks like a variant/message definition file."

    @classmethod
    def _graph_item(cls, kind: str, name: str, line: int) -> dict:
        return {
            "type": kind,
            "name": name,
            "protocol": "minip",
            "file": cls._FRAME,
            "line": line,
            "reason": f"{name} needs a monitor | or a guard",
            "priority": "high",
        }

    def test_suggestions_render_a_count_line_a_table_and_each_hint(self):
        md = format_tool_body(
            "ivy_quality",
            {
                "suggestions": [
                    self._graph_item("uncovered_action", "recv", 10),
                    self._graph_item("unguarded_state", "count", 5),
                    {
                        "type": "pattern_hint",
                        "message": self._HINT,
                        "line": 0,
                        "priority": "low",
                    },
                ],
                "context": {"file": self._FRAME, "line": 0, "action": None},
            },
        )
        assert md == "\n".join(
            [
                "## Quality Suggestions (3)",
                "**Types**: 1 uncovered_action, 1 unguarded_state, 1 pattern_hint",
                "",
                "| Type | Name | File | Line | Priority | Reason |",
                "| --- | --- | --- | --- | --- | --- |",
                f"| uncovered_action | `recv` | `{self._FRAME}` | 10 | high | "
                "recv needs a monitor \\| or a guard |",
                f"| unguarded_state | `count` | `{self._FRAME}` | 5 | high | "
                "count needs a monitor \\| or a guard |",
                "",
                f"- {self._HINT}",
            ]
        )

    def test_the_table_shows_fifty_rows_and_says_how_many_it_left_out(self):
        items = [self._graph_item("uncovered_action", f"a{i}", i) for i in range(51)]
        md = format_tool_result(
            "ivy_quality",
            {"suggestions": items, "context": None, "total": 60, "truncated": True},
        )
        lines = md.splitlines()
        assert len([ln for ln in lines if ln.startswith("| uncovered_action |")]) == 50
        assert "| uncovered_action | `a50` |" not in md
        assert lines[-3:] == ["*(showing 50 of 51 rows)*", "", "*(showing 51 of 60)*"]

    @pytest.mark.parametrize(
        "reply",
        [
            {"suggestions": [], "context": None},
            {"suggestions": [], "context": None, "error": "ValueError: boom"},
        ],
    )
    def test_a_reply_with_no_suggestion_renders_without_raising(self, reply):
        md = format_tool_body("ivy_quality", reply)
        assert md == "## Quality Suggestions (0)\n\nNo suggestions in this reply."


# ---------------------------------------------------------------------------
# ivy_status (mode="health")
# ---------------------------------------------------------------------------


class TestHealthCheckFormatter:
    def test_basic(self):
        md = format_tool_result(
            "ivy_status",
            {
                "mode": "health",
                "success": True,
                "server": {"workspace": "/tmp/test", "staging_dir": None},
                "model_status": {"state": "ready"},
                "capabilities": {"ivy_check": True, "ivyc": False, "ivy_show": True},
                "workspace_files": 42,
                "tool_metrics": {
                    "ivy_verify": {
                        "call_count": 5,
                        "avg_duration_seconds": 2.3,
                        "error_count": 0,
                        "timeout_count": 0,
                    }
                },
            },
        )
        assert "Health Check" in md
        assert "ready" in md
        assert "[+] `ivy_check`" in md
        assert "[-] `ivyc`" in md
        assert "ivy_verify" in md

    def test_engine_section(self):
        md = format_tool_result(
            "ivy_status",
            {
                "mode": "health",
                "success": True,
                "server": {"workspace": "/tmp/test", "staging_dir": None},
                "engine": _ENGINE_COMPARED,
            },
        )
        assert "### Engine" in md
        for line in _ENGINE_COMPARED_LINES:
            assert f"\n{line}" in md

    def test_no_engine_section_without_the_field(self):
        md = format_tool_result(
            "ivy_status",
            {
                "mode": "health",
                "success": True,
                "server": {"workspace": "/tmp/test", "staging_dir": None},
            },
        )
        assert "### Engine" not in md


class TestHealthIvyInstall:
    """The health body states the server's Ivy install record.

    The health runbook decides on its ``origin`` and ``match``, and on stdio the
    body is the only place a model reads it.
    """

    def test_the_install_record_is_a_section_of_its_own(self) -> None:
        md = format_tool_body(
            "ivy_status",
            {
                "mode": "health",
                "ivy_install": {
                    "origin": "/venv/lib/ivy/ivy_check.py",
                    "canonical_root": "/repo/panther_ivy",
                    "match": None,
                    "process": "mcp",
                },
            },
        )

        assert "### Ivy install" in md
        assert "**origin**: `/venv/lib/ivy/ivy_check.py`" in md
        assert "**canonical_root**: `/repo/panther_ivy`" in md
        assert "**match**: null" in md
        assert "**process**: `mcp`" in md

    def test_an_unrecorded_install_says_so(self) -> None:
        md = format_tool_body(
            "ivy_status",
            {"mode": "health", "ivy_install": "unavailable (not recorded)"},
        )

        assert "**Ivy install**: unavailable (not recorded)" in md


# ---------------------------------------------------------------------------
# ivy_analysis (mode="scope")
# ---------------------------------------------------------------------------


class TestScopeFormatter:
    def test_with_mirrors(self):
        md = format_tool_result(
            "ivy_analysis",
            {
                "mode": "scope",
                "file": "quic_types.ivy",
                "abs_path": "/tmp/quic_types.ivy",
                "endpoint_mirrors": ["quic_server_test_stream.ivy"],
                "endpoint_mirror_count": 1,
                "tester_role": "client",
                "include_closure_size": 5,
            },
        )
        assert "Scope" in md
        assert "quic_types.ivy" in md
        assert "client" in md


# ---------------------------------------------------------------------------
# ivy_visualize
# ---------------------------------------------------------------------------


def _render_visualize(mode: str, result: dict) -> str:
    """Render a real handler result the way the MCP layer does (mode injected)."""
    return format_tool_result("ivy_visualize", {"mode": mode, **result})


def _build_graph_with_labels_unlike_ids():
    """Two actions whose ids differ from their names, sharing one variable."""
    from ivy_lsp.core.analysis.requirement_graph import (
        ActionNode,
        EdgeType,
        RequirementNode,
        StateVarNode,
        node_id,
    )
    from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel

    graph = ScopedRequirementModel()
    r_w = RequirementNode(
        id="/test/quic.ivy:15",
        kind="ensure",
        formula_text="conn_state(C) := sending",
        line=15,
        start_col=0,
        file="/test/quic.ivy",
        monitor_action="act:send",
        mixin_kind="after",
    )
    r_r = RequirementNode(
        id="/test/quic.ivy:25",
        kind="require",
        formula_text="conn_state(C) = open",
        line=25,
        start_col=0,
        file="/test/quic.ivy",
        monitor_action="act:recv",
        mixin_kind="before",
    )
    graph.add_file_requirements("/test/quic.ivy", [r_w, r_r])
    for action_id, name, line in (
        ("act:send", "send_pkt", 10),
        ("act:recv", "recv_pkt", 20),
    ):
        graph.add_action(
            ActionNode(
                id=node_id("", action_id),
                name=name,
                qualified_name=f"quic.{name}",
                file="/test/quic.ivy",
                line=line,
                protocol="",
            )
        )
    graph.add_state_var(
        StateVarNode(
            id="/conn_state",
            name="conn_state",
            qualified_name="quic.conn_state",
            file="/test/quic.ivy",
            line=3,
            is_relation=False,
            protocol="",
        )
    )
    graph.add_edge("/act:send", EdgeType.WRITES, "/conn_state")
    graph.add_edge(r_r.id, EdgeType.READS, "/conn_state")
    return graph


class TestVisualizeFormatter:
    """Each graph formatter, fed real handler output (57 Q3)."""

    def test_dependencies(self):
        """maxItems=2: the ranked view's top two nodes and the one edge between them.

        Every node has degree 2, so the order is by id: conn_state, recv_pkt,
        send_pkt (engine-landing 60 Q1/Q5). send_pkt is cut, and only the
        ``reads`` edge joins the kept nodes.
        """
        from ivy_lsp.lsp.viz_graphs import handle_action_dependency_graph
        from tests.helpers.graph_views import GraphServer, shared_state_graph

        server = GraphServer(shared_state_graph())
        result = handle_action_dependency_graph(
            server, {"includeStateVars": True, "maxItems": 2}
        )
        md = _render_visualize("dependencies", result)
        assert "## Action Dependencies" in md
        assert "**Nodes**: 2 of 3" in md
        assert "**Edges**: 1 of 3" in md
        assert "| `conn_state` | stateVar |" in md
        assert "| `recv_pkt` | action |" in md
        assert "| `conn_state` | `recv_pkt` | reads |" in md
        assert "`send_pkt`" not in md
        # Its count row names the cut; no bare marker.
        assert "*(truncated)*" not in md

    def test_dependencies_reads_label_not_id(self):
        from ivy_lsp.lsp.viz_graphs import handle_action_dependency_graph
        from tests.helpers.graph_views import GraphServer

        server = GraphServer(_build_graph_with_labels_unlike_ids())
        result = handle_action_dependency_graph(server, {})
        md = _render_visualize("dependencies", result)
        assert "| `send_pkt` | action |" in md
        assert "| `recv_pkt` | action |" in md
        assert "| `send_pkt` | `recv_pkt` | `conn_state` |" in md
        assert "act:send" not in md

    def test_state_machine(self):
        from ivy_lsp.lsp.viz_graphs import handle_state_machine_view
        from tests.helpers.graph_views import GraphServer, state_machine_graph

        server = GraphServer(state_machine_graph())
        result = handle_state_machine_view(server, {})
        md = _render_visualize("state_machine", result)
        assert "## State Machine View" in md
        assert "**Nodes**: 2" in md
        assert "**Transitions**: 2" in md
        assert "| `conn_state` | state |" in md
        assert "| `conn_valid` | invariant |" in md
        assert "| `recv_pkt` | `conn_state` | `conn_state` |" in md
        assert "conn_state(C) = open" in md

    def test_state_machine_renders_totals(self):
        from ivy_lsp.lsp.viz_graphs import handle_state_machine_view
        from tests.helpers.graph_views import GraphServer, state_machine_graph

        server = GraphServer(state_machine_graph())
        result = handle_state_machine_view(server, {"maxItems": 1})
        md = _render_visualize("state_machine", result)
        assert "**Nodes**: 1 of 2" in md
        assert "**Transitions**: 1 of 2" in md

    def test_layers(self):
        """A layer's actions render sorted by name (engine-landing 60 Q11)."""
        from ivy_lsp.lsp.viz_graphs import handle_layered_overview
        from tests.helpers.graph_views import GraphServer, two_action_graph

        server = GraphServer(two_action_graph())
        result = handle_layered_overview(server, {})
        md = _render_visualize("layers", result)
        assert "## Layered Overview" in md
        assert "| `/test/quic.ivy` | 2 | 2: `recv_pkt`, `send_pkt` | 1: `sent` |" in md

    def test_layers_by_module_renders_total(self):
        """maxItems=1 keeps the first module key: ``other`` sorts before ``quic``."""
        from ivy_lsp.core.analysis.requirement_graph import ActionNode
        from ivy_lsp.lsp.viz_graphs import handle_layered_overview
        from tests.helpers.graph_views import GraphServer, two_action_graph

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
        server = GraphServer(graph)
        result = handle_layered_overview(server, {"groupBy": "module", "maxItems": 1})
        md = _render_visualize("layers", result)
        assert "**Layers**: 1 of 2" in md
        assert "| `other` | 0 | 1: `close_conn` | 0 |" in md
        assert "**quic**" not in md
        # Its count row names the cut; no bare marker.
        assert "*(truncated)*" not in md


# ---------------------------------------------------------------------------
# ivy_visualize (mode="summary" and mode="requirements")
# ---------------------------------------------------------------------------


class TestModelSummaryFormatter:
    """The summary and requirements formatters, fed real handler output (57 Q3)."""

    def test_summary_table(self):
        from ivy_lsp.lsp.visualization import handle_model_summary_table
        from tests.helpers.graph_views import GraphServer, two_action_graph

        server = GraphServer(two_action_graph())
        result = handle_model_summary_table(server, {})
        md = _render_visualize("summary", result)
        assert "## Model Summary" in md
        assert "| `send_pkt` | 2 | 1 | 0 |" in md
        assert "| `recv_pkt` | 0 | 0 | 0 |" in md
        assert "**Totals**: 2 actions, 2 requirements, 1 state vars, 0/0 RFC tags" in md

    def test_summary_table_says_what_was_not_read(self):
        from ivy_lsp.lsp.visualization import handle_model_summary_table
        from tests.helpers.graph_views import GraphServer, two_action_graph

        result = handle_model_summary_table(GraphServer(two_action_graph()), {})
        result["warnings"] = ["Folder not searched for manifests: a cannot be read."]
        md = _render_visualize("summary", result)
        assert md.count("> **Warning**: Folder not searched for manifests: a") == 1

    def test_summary_table_renders_total_and_has_more(self):
        from ivy_lsp.lsp.visualization import handle_model_summary_table
        from tests.helpers.graph_views import GraphServer, two_action_graph

        server = GraphServer(two_action_graph())
        result = handle_model_summary_table(server, {})
        # What the MCP layer's limit=1 adds on top of the handler's result.
        result["rows"] = result["rows"][:1]
        result.update({"truncated": True, "total": 2, "hasMore": True})
        md = _render_visualize("summary", result)
        assert "*(showing 1 of 2 rows)*" in md
        assert "*(more rows available)*" in md

    def test_requirements(self):
        from ivy_lsp.lsp.visualization import handle_action_requirements
        from tests.helpers.graph_views import GraphServer, two_action_graph

        server = GraphServer(two_action_graph())
        result = handle_action_requirements(server, {})
        md = _render_visualize("requirements", result)
        assert "## Action Requirements" in md
        assert "**`send_pkt`** (2 requirements)" in md
        assert "| before | `require` | conn_state(C) = open |" in md
        assert "| after | `ensure` | sent(C, P) |" in md
        assert "**`recv_pkt`** (0 requirements)" in md


_A_WARNING = "protocol-testing/p/ is not searched: the project excludes it"


@pytest.mark.parametrize(
    ("tool", "reply"),
    [
        *(
            ("ivy_visualize", {"mode": mode})
            for mode in (
                "dependencies",
                "state_machine",
                "layers",
                "summary",
                "requirements",
            )
        ),
        ("ivy_visualize", {"mode": "requirements", "actions": [{"actionName": "a"}]}),
        ("ivy_patterns", {"mode": "check"}),
        ("ivy_patterns", {"mode": "analyze"}),
        ("ivy_patterns", _analyze_reply(60)),
        ("ivy_patterns", {"mode": "validate"}),
        ("ivy_patterns", _validate_reply(60)),
        ("ivy_patterns", {"mode": "compare"}),
        ("ivy_patterns", {"mode": "scaffold"}),
        ("ivy_quality", {"checks": [{"check": "a", "passed": True}]}),
        ("ivy_quality", {"suggestions": []}),
        ("ivy_quality", {"suggestions": [{"type": "uncovered_action", "name": "a"}]}),
        ("ivy_analysis", {"mode": "includes", "file": "a.ivy", "includes": []}),
        ("ivy_analysis", {"mode": "includes", "file": "a.ivy", "included_by": ["b"]}),
        ("ivy_analysis", {"mode": "includes", "entry_points": ["a.ivy"]}),
        ("ivy_analysis", {"mode": "includes", "files": {"a.ivy": {}}}),
        ("ivy_analysis", {"mode": "scope", "file": "a.ivy"}),
        ("ivy_status", {"mode": "capabilities", "cli_tools": {"ivyc": True}}),
        ("ivy_status", {"mode": "health", "server": {"workspace": "/w"}}),
        ("ivy_compile", {"error_summary": "no"}),
        ("ivy_model_info", {"content": "object a = {}"}),
        ("ivy_diagnostics", {"mode": "structural"}),
        ("ivy_diagnostics", {"mode": "full", "layer_errors": [{"layer": "a"}]}),
        ("ivy_diagnostics", {"mode": "collisions"}),
        ("ivy_diagnostics", {"mode": "dashboard"}),
        ("ivy_extract_requirements", {"requirements": [{"id": "rfc1:1"}]}),
        ("ivy_extract_requirements", {"yaml": "requirements: {}"}),
        ("ivy_iut_test", {"test_stdout": "no"}),
        ("ivy_verify", {"cached": True, "counterexample_trace": "x = 0"}),
        ("ivy_coverage", {"total": 2, "covered": 1, "uncovered_ids": ["r1"]}),
        ("ivy_coverage", {"matrix": [{"id": "r1", "level": "MUST"}]}),
        ("ivy_coverage", {"unguardedStateVars": [{"name": "a", "file": "a.ivy"}]}),
        ("ivy_coverage", {"delta_direction": "improved", "recovered": ["r1"]}),
        ("ivy_manifest", {"new_requirements_found": 1}),
        ("ivy_workflow_state", {"entries": [{"event_id": "e1", "ts": "t"}]}),
    ],
)
def test_a_warning_stands_under_the_heading(tool, reply):
    """There a reply cut at its end still shows it; a blank line ends the quote."""
    md = format_tool_body(tool, {**reply, "warnings": [_A_WARNING]})
    plain = format_tool_body(tool, reply)

    heading, rest = plain.split("\n", 1)
    assert md == f"{heading}\n\n> **Warning**: {_A_WARNING}\n\n{rest}"


@pytest.mark.parametrize(
    "tool",
    [
        "ivy_index",
        "ivy_search",
        "ivy_propagation",
        "ivy_rfc",
        "ivy_readback",
        "ivy_assumptions",
        "ivy_workspace",
    ],
)
def test_a_warning_opens_a_body_with_no_heading(tool):
    """Wherever the result holds it: also the one that a server adds at the end."""
    reply = {"text": "one\ntwo", "pairs": [{"a": 1}]}

    md = format_tool_body(tool, {**reply, "warnings": [_A_WARNING, "b"]})

    said = f"> **Warning**: {_A_WARNING}\n> **Warning**: b\n\n"
    assert md == said + format_tool_body(tool, reply)


def test_a_warning_stands_above_the_model_information_of_a_section():
    block = {"requirements": [], "unlisted_total": 0}
    reply = {"rfc": "4271", "model_information": block, "text": "one\ntwo"}

    md = format_tool_body("ivy_rfc", {**reply, "warnings": [_A_WARNING]})

    said = f"> **Warning**: {_A_WARNING}\n\n"
    assert md == said + format_tool_body("ivy_rfc", reply)


@pytest.mark.parametrize(
    "reply",
    [{"total": 2, "covered": 1, "uncovered_ids": ["r1"]}, {"matrix": [{"id": "r1"}]}],
    ids=["stats", "matrix"],
)
@pytest.mark.parametrize(
    "tags, said",
    [
        (["rfc1:9"], "1 RFC tag has a warning"),
        (["rfc1:9", "rfc1:8"], "2 RFC tags have a warning"),
    ],
)
def test_the_table_of_tag_warnings_is_announced_under_the_heading(reply, tags, said):
    """It stays last, for it can be long, and a cut takes the end of a body."""
    row = {"kind": "coarse", "count": 1, "sites": [], "text": "is not exact."}
    rows = [{"tag": tag, **row} for tag in tags]

    md = format_tool_body("ivy_coverage", {**reply, "tag_warnings": rows})

    where = "in the table Tag Warnings, the last of this reply (`tag_warnings`)"
    line = f"> **Warning**: {said}, {where}."
    assert md.splitlines()[1:4] == ["", line, ""]
    assert md.index("r1") < md.index("### Tag Warnings")
    assert md.count(line) == 1


class TestVisualizeFormatterRegistry:
    def test_each_mode_resolves_to_a_distinct_formatter(self):
        """57 Q11: one formatter per mode, no shape-sniffing dispatcher."""
        _assert_a_formatter_for_each_mode(
            "ivy_visualize",
            ["dependencies", "state_machine", "layers", "summary", "requirements"],
        )


# ---------------------------------------------------------------------------
# ivy_patterns (mode="scaffold")
# ---------------------------------------------------------------------------


class TestPatternScaffoldFormatter:
    @pytest.mark.asyncio
    async def test_generated_code(self, tmp_path, caplog):
        """Each file the reply's ``files`` holds: its target, template and content."""
        md, _ = await _render_patterns(
            tmp_path, caplog, pattern_call(tmp_path, "scaffold")
        )

        assert "## Pattern Scaffold" in md
        assert "**Protocol**: linep" in md
        assert "**Pattern**: serdes" in md
        assert "**Layer**: 13" in md
        assert "**Dependencies**: `variants`" in md
        assert "### `linep/linep_stack/linep_ser.ivy`" in md
        assert "**Template**: `serdes/binary_ser.ivy`" in md
        assert (
            "```ivy\n#lang ivy1.7\nobject linep_ser = {\n    action write\n}\n```"
        ) in md
        assert "### `linep/linep_stack/linep_deser.ivy`" in md
        assert "**Template**: `serdes/binary_deser.ivy`" in md
        assert (
            "```ivy\n#lang ivy1.7\nobject linep_deser = {\n    action read\n}\n```"
        ) in md

    @pytest.mark.asyncio
    async def test_a_pattern_with_no_layer_and_no_dependencies(self, tmp_path, caplog):
        args = {**pattern_call(tmp_path, "scaffold"), "pattern": "variants"}
        md, reply = await _render_patterns(tmp_path, caplog, args)

        assert reply["layer"] is None
        assert reply["dependencies"] == []
        assert "**Layer**: —" in md
        assert "**Dependencies**: none" in md
        assert "### `linep/linep_stack/linep_message.ivy`" in md
        assert "**Template**: `variants/frame.ivy`" in md

    @pytest.mark.asyncio
    async def test_each_file_names_its_unfilled_placeholders(self, tmp_path, caplog):
        """Under the template line and before the code: a description where one is."""
        md, _ = await _render_patterns(
            tmp_path,
            caplog,
            entity_scaffold_call(tmp_path, roles=["peer"], variant_names=["hello"]),
        )

        assert (
            "**Template**: `entities/symmetric.ivy`\n"
            "**Unfilled placeholders**:\n"
            "- `{id_type}`: identifier type for endpoints\n"
            "- `{role_b}`\n"
            "- `{variant_1}`\n"
            "- `{net_module}`\n"
            "```ivy\n"
        ) in md

    @pytest.mark.asyncio
    async def test_a_file_with_every_placeholder_filled_says_none(
        self, tmp_path, caplog
    ):
        md, _ = await _render_patterns(
            tmp_path, caplog, pattern_call(tmp_path, "scaffold")
        )

        for template in ("serdes/binary_ser.ivy", "serdes/binary_deser.ivy"):
            assert (
                f"**Template**: `{template}`\n"
                "**Unfilled placeholders**: none\n"
                "```ivy\n"
            ) in md


# ---------------------------------------------------------------------------
# A deep index that ended early, on each reply that carries it
# ---------------------------------------------------------------------------

_LONG = [f"rfc9000:{i}.{'x' * 80}" for i in range(200)]
#: A tool and a reply of it whose body is long, as its handler returns it.
_READINGS = {
    "coverage stats": (
        "ivy_coverage",
        {"total": 200, "covered": 0, "uncovered_ids": _LONG},
    ),
    "coverage matrix": (
        "ivy_coverage",
        {"matrix": [{"id": rid, "level": "MUST"} for rid in _LONG]},
    ),
    "coverage gaps": (
        "ivy_coverage",
        {
            "summary": {"totalRfcReqs": 1, "uncoveredRfcCount": 1},
            "unguardedStateVars": [{"name": rid, "file": rid} for rid in _LONG],
        },
    ),
    "coverage diff": (
        "ivy_coverage",
        {"delta_direction": "decreased", "delta_percent": -1.0, "new_gaps": _LONG},
    ),
    "coverage diff not compared": (
        "ivy_coverage",
        {
            "current_scope_reading": {"read_as": "test_scope"},
            "analysed": {"files": 1, "of": 2},
            "warnings": _LONG,
        },
    ),
    "analysis scope": (
        "ivy_analysis",
        {
            "mode": "scope",
            "file": "a.ivy",
            "test_scope": None,
            "endpoint_mirrors": _LONG,
        },
    ),
    "analysis scope of a test": (
        "ivy_analysis",
        {
            "mode": "scope",
            "file": "a_test.ivy",
            "test_scope": {"path": "a_test.ivy", "kind": "entry_point"},
            "endpoint_mirrors": _LONG,
        },
    ),
    "diagnostics": (
        "ivy_diagnostics",
        {"mode": "full", "diagnostics": [], "by_source": dict.fromkeys(_LONG, 1)},
    ),
    "diagnostics with an issue": (
        "ivy_diagnostics",
        {
            "mode": "full",
            "diagnostics": [
                {
                    "file": "a.ivy",
                    "line": 3,
                    "severity": "error",
                    "code": "unused",
                    "message": "bad",
                    "source": "structural",
                }
            ],
            "error_count": 1,
            "by_source": dict.fromkeys(_LONG, 1),
        },
    ),
    "search": (
        "ivy_search",
        {"query": "hold", "results": [{"id": rid} for rid in _LONG]},
    ),
    "search with a note": (
        "ivy_search",
        {
            "query": "hold",
            "results": [{"id": rid} for rid in _LONG],
            "note": "None of the records in this scope carries an RFC description.",
        },
    ),
}


@pytest.mark.parametrize(("tool", "reply"), _READINGS.values(), ids=_READINGS)
def test_a_reply_from_a_deep_index_that_ended_early_says_so(tool, reply):
    """Once, in the words of the model listing, and before a long body is cut."""
    line = (
        "**Deep index ended early**: 1 of 2 test entry points and "
        "verification harnesses re-read"
    )
    note = {"deep_index_ended_early": {"reread": 1, "of": 2}}
    listing = format_tool_body("ivy_model_info", note)
    said = format_tool_body(tool, {**reply, **note})
    unsaid = format_tool_body(tool, reply)

    assert line in listing.splitlines()
    assert len(said) > 2000
    assert said[:500].splitlines().count(line) == 1
    # Nothing else of the reply changes.
    assert said.replace(line + "\n", "", 1) == unsaid


def test_the_package_offers_no_private_name():
    assert [name for name in formatters.__all__ if name.startswith("_")] == []
