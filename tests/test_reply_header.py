"""The reply header's writer and reader, pinned to each other.

The header is the fixed block every ivy-tools reply opens with: the outcome
lines, the context banner, the preserved-output line and the values hooks read.
The engine writes it with :func:`ivy_lsp.mcp.outcome.format_reply_header`; the
plugin reads it with the byte-vendored copy of
:func:`ivy_lsp.mcp.outcome.parse_reply_header`. One round trip here and one in
the plugin keep the two halves of the grammar from drifting.
"""

from __future__ import annotations

import pytest

from ivy_lsp.mcp import outcome as oc

pytestmark = pytest.mark.unit

_BANNER = "> **Workspace**: bgp | **Files**: 3/40 | **Scope**: whole model (40 files)"
_POINTER = {
    "digest": "ab" * 32,
    "size": 1234,
    "sub_kind": "tool_output",
    "protocol": "bgp",
}
_PATH = "/state/preserved/tool_output/" + "ab" * 32


def _fail_result() -> dict:
    witness = {oc.WITNESS_NO_OBLIGATIONS: ["iso_c"], "other": {"kept": "out"}}
    contract = oc.make(
        "ivy_verify",
        oc.FAIL,
        reason="check_failed",
        detail="isolate iso_a failed\nsee the counterexample \\ below",
        evidence_=oc.evidence(
            kind="checks",
            evaluated=3,
            discharged=1,
            refuted=2,
            skipped=0,
            subjects=["iso_a", "iso_b"],
            unevaluated=["iso_d"],
            witness=witness,
        ),
        mode="fan_out",
        subject="iso_a",
        partial=True,
    )
    return {
        "outcome": contract,
        "success": False,
        "duration_seconds": 2.6789,
        "isolate": "iso_a",
        "protocol": "bgp",
        "trusted": False,
        "axiom_count": 0,
        "message": "two lines\nof message",
        "check_results": {
            "failed": 2,
            "total": 5,
            "failed_checks": [
                {"isolate": "iso_a"},
                {"isolate": "iso_b"},
                {"isolate": "iso_a"},
            ],
        },
        "preserved_output": dict(_POINTER),
        "journal_event_ids": ["ev1", "ev2"],
        "record_id": "D-0001",
        "raw_output": "never in the header",
    }


def test_a_header_round_trips_every_value_a_hook_reads() -> None:
    result = _fail_result()
    header = oc.format_reply_header(result, banner=_BANNER, preserved_path=_PATH)

    parsed = oc.parse_reply_header(header)

    assert parsed is not None
    assert parsed["outcome"] == {
        "contract_version": oc.CONTRACT_VERSION,
        "status": oc.FAIL,
        "reason": "check_failed",
        "detail": "isolate iso_a failed\nsee the counterexample \\ below",
        "evidence": {
            "kind": "checks",
            "evaluated": 3,
            "discharged": 1,
            "refuted": 2,
            "skipped": 0,
            "subjects": ["iso_a", "iso_b"],
            "unevaluated": ["iso_d"],
            "witness": {oc.WITNESS_NO_OBLIGATIONS: ["iso_c"]},
        },
        "partial": True,
        "mode": "fan_out",
        "subject": "iso_a",
    }
    assert parsed["banner"] == {
        "Workspace": "bgp",
        "Files": "3/40",
        "Scope": "whole model (40 files)",
    }
    assert parsed["preserved_output"] == {**_POINTER, "path": _PATH}
    assert parsed["success"] is False
    assert parsed["duration_seconds"] == pytest.approx(2.68)
    assert parsed["isolate"] == "iso_a"
    assert parsed["protocol"] == "bgp"
    assert parsed["trusted"] is False
    assert parsed["axiom_count"] == 0
    assert parsed["message"] == "two lines\nof message"
    assert parsed["check_results"] == {
        "failed": 2,
        "total": 5,
        "failed_checks": [{"isolate": "iso_a"}, {"isolate": "iso_b"}],
    }
    assert parsed["journal_event_ids"] == ["ev1", "ev2"]
    assert parsed["record_id"] == "D-0001"
    assert "raw_output" not in parsed


def test_the_header_opens_with_the_outcome_and_ends_with_a_blank_line() -> None:
    header = oc.format_reply_header(
        _fail_result(), banner=_BANNER, preserved_path=_PATH
    )

    lines = header.split("\n")
    assert lines[0] == "**Outcome**: FAIL"
    assert header.endswith("\n\n")
    assert _BANNER in lines


def test_the_reader_reads_the_leading_block_only() -> None:
    passed = {
        "outcome": oc.make(
            "ivy_status", oc.PASS, evidence_=oc.evidence(evaluated=1, discharged=1)
        )
    }
    header = oc.format_reply_header(passed)
    body = "## Body\n**Outcome**: FAIL\n**Record id**: body-id\n"

    parsed = oc.parse_reply_header(header + body)

    assert parsed is not None
    assert parsed["outcome"]["status"] == oc.PASS
    assert "record_id" not in parsed


@pytest.mark.parametrize(
    "text",
    [
        "",
        "## Ivy Capabilities\n**Outcome**: PASS\n",
        '{"success": true}',
        "**Reason**: timeout\n",
    ],
)
def test_a_text_that_does_not_open_with_the_outcome_has_no_header(text: str) -> None:
    assert oc.parse_reply_header(text) is None


def test_a_result_that_was_not_preserved_keeps_the_engines_reason() -> None:
    result = {
        "outcome": oc.make(
            "ivy_coverage", oc.PASS, evidence_=oc.evidence(evaluated=1, discharged=1)
        ),
        "preserved_output": "not preserved: no protocol named",
    }

    parsed = oc.parse_reply_header(oc.format_reply_header(result))

    assert parsed is not None
    assert parsed["preserved_output"] == "not preserved: no protocol named"


def test_an_experiment_summary_is_named_by_its_file_never_written_out() -> None:
    result = {
        "outcome": oc.make(
            "ivy_iut_test",
            oc.PASS,
            evidence_=oc.evidence(kind="artifacts", evaluated=1, discharged=1),
        ),
        "verdict": "NO_VIOLATION_FOUND",
        "output_dir": "/runs/x",
        "test_name": "bgp_test",
        "iut_name": "frr",
        "experiment_summary": {"tests": [{"name": "bgp_test", "status": "PASS"}]},
    }

    header = oc.format_reply_header(result)
    parsed = oc.parse_reply_header(header)

    assert "**Experiment summary**: `/runs/x/experiment_summary.json`" in header.split(
        "\n"
    )
    assert parsed is not None
    assert parsed["experiment_summary"] == "/runs/x/experiment_summary.json"
    assert parsed["output_dir"] == "/runs/x"
    assert parsed["verdict"] == "NO_VIOLATION_FOUND"


def test_a_result_with_no_outcome_still_gets_one() -> None:
    header = oc.format_reply_header({"success": True})

    parsed = oc.parse_reply_header(header)

    assert parsed is not None
    assert parsed["outcome"]["status"] == oc.PASS


def test_a_manifest_validate_reply_keeps_its_counts_even_at_zero() -> None:
    # The plugin's ivy_manifest digest prints a pair for each reply key its mode
    # writes, at 0 too, so an empty `results` list must still reach the header.
    validate = {
        "outcome": oc.make(
            "ivy_manifest",
            oc.VACUOUS,
            reason="no_obligations",
            evidence_=oc.evidence(kind="files"),
        ),
        "results": [],
        "total_manifests": 0,
    }

    parsed = oc.parse_reply_header(oc.format_reply_header(validate))

    assert parsed is not None
    assert parsed["total_manifests"] == 0
    assert parsed["results"] == 0
    assert "reports" not in parsed


def test_a_manifest_staleness_reply_names_its_stale_manifests() -> None:
    witness = {"stale": ["a.yaml"], oc.WITNESS_NO_OBLIGATIONS: ["c.yaml"]}
    staleness = {
        "outcome": oc.make(
            "ivy_manifest",
            oc.PASS,
            detail="2 manifest(s) measured, 1 stale",
            evidence_=oc.evidence(
                "files",
                evaluated=2,
                discharged=2,
                subjects=["a.yaml", "b.yaml"],
                witness=witness,
            ),
        ),
        "reports": [{"path": "a.yaml"}, {"path": "b.yaml"}],
    }

    parsed = oc.parse_reply_header(oc.format_reply_header(staleness))

    assert parsed is not None
    assert parsed["reports"] == 2
    assert parsed["outcome"]["evidence"]["witness"] == witness
